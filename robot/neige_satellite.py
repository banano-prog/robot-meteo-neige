"""Neige réellement au sol, vue par satellite, puis tenue à jour heure par heure avec la météo.

Photos : Sentinel-2 L2A (Copernicus, usage commercial permis), une tous les 2 à 5 jours. Méthodes publiées, rien d'inventé :
- part de neige d'un point : FSC = 0,5 tanh(2,65 NDSI - 1,42) + 0,5 (Gascoin et al. 2020, neige Copernicus/Theia) ;
- nuages : masque SCL de l'ESA élargi ; points cachés (forêt, nuages) complétés par altitude et exposition (Parajka 2010, Krajci 2014) ;
- entre deux photos : épaisseur d'eau de la neige, chutes ajoutées, fonte par degré-jour (Hock 2003, facteur saisonnier de SNOW-17), part de neige selon le modèle Noah (Ek 2003) ;
- nouvelle photo : elle remplace le calcul là où le sol est visible (insertion directe, Rodell et Houser 2004).
Altitude : Copernicus DEM GLO-30 ; forêt : ESA WorldCover (CC BY 4.0). Aucune clé, aucun compte."""
import io, json, math, os, re, time, urllib.request, numpy as np, rasterio
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as nd
from rasterio.vrt import WarpedVRT
from rasterio.transform import from_origin
from rasterio.enums import Resampling as RS
from rasterio.warp import transform as reprojeter
os.environ.update(AWS_NO_SIGN_REQUEST='YES', GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MAX_RETRY='4', GDAL_HTTP_RETRY_DELAY='2', GDAL_HTTP_TIMEOUT='40')
S2 = 'https://sentinel-cogs.s3.us-west-2.amazonaws.com'; J = 86400; RECUL = 45
# mm d'eau fondus par heure et par degré au-dessus de 0 : facteur saisonnier de SNOW-17 (Anderson 2006), 1,8 mm par degré-jour au solstice d'hiver, 4,4 à celui d'été
fonte = lambda t: (3.1 + 1.3 * math.sin(2 * math.pi * (t / J - 79.5) / 365.2425)) / 24
SNUP = 40.            # mm d'eau pour couvrir l'herbe en entier (table du modèle Noah, prairie)
part = lambda e: np.clip(1 - (np.exp(-2.6 * np.clip(e / SNUP, 0, 1)) - np.clip(e / SNUP, 0, 1) * math.exp(-2.6)), 0, 1)
_e = np.linspace(0, SNUP, 401); eau = lambda f: np.interp(f, part(_e), _e)

def lire_tout(url, essais=4):
    for k in range(essais):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'carte-3d'}), timeout=40).read()
        except Exception:
            if k == essais - 1: raise
            time.sleep(2 * k + 1)

class Zone:
    """un carré de la carte, en n x n points ; repère de la carte : X3857 = x / k + cx, Y3857 = cy - z / k"""
    def __init__(s, geo, x, z, cote, n):
        s.g, s.x, s.z, s.cote, s.n, s.pas = geo, x, z, cote, n, cote / n; k = geo['k']; s.tr = from_origin(x / k + geo['cx'], geo['cy'] - z / k, s.pas / k, s.pas / k)
        c = (np.arange(9) / 8 - 0) * cote; X, Z = np.meshgrid(x + c, z + c); s.lon, s.lat = map(np.array, reprojeter('EPSG:3857', 'EPSG:4326', (X.ravel() / k + geo['cx']).tolist(), (geo['cy'] - Z.ravel() / k).tolist()))
    def lire(s, url, mode=RS.average, fond=0):
        for k in range(3):
            try:
                with rasterio.open(url) as r, WarpedVRT(r, crs='EPSG:3857', transform=s.tr, width=s.n, height=s.n, resampling=mode if s.pas > 12 else (RS.nearest if mode == RS.mode else RS.bilinear), nodata=fond) as v: return v.read(1).astype('f4')
            except rasterio.errors.RasterioIOError as e:
                if '404' in str(e) or 'does not exist' in str(e): raise FileNotFoundError(url)
                if k == 2: raise
                time.sleep(2)
    def fond(s):
        """altitude, exposition au nord et forêt, une fois pour toutes"""
        a = np.zeros((s.n, s.n), 'f4'); f = np.zeros_like(a)
        for la in range(math.floor(s.lat.min()), math.floor(s.lat.max()) + 1):
            for lo in range(math.floor(s.lon.min()), math.floor(s.lon.max()) + 1):
                q = f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM"
                try: v = s.lire(f'https://copernicus-dem-30m.s3.amazonaws.com/{q}/{q}.tif', RS.bilinear); a = np.where(v > 0, v, a)
                except FileNotFoundError: pass
        for la in {3 * math.floor(v / 3) for v in s.lat}:
            for lo in {3 * math.floor(v / 3) for v in s.lon}:
                q = f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"
                try: v = s.lire(f'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{q}_Map.tif', RS.mode); f = np.where(v > 0, v == 10, f)
                except FileNotFoundError: pass
        gy, gx = np.gradient(nd.gaussian_filter(a, 2), s.pas); s.alt, s.foret = a, f > .5; s.nord = gy / np.sqrt(1 + gx * gx + gy * gy)  # z vers le sud : le sol monte vers le sud = versant nord
        return s

def carres(zones):
    """tuiles Sentinel-2 (grille militaire MGRS, 109,8 km de côté) qui touchent les zones"""
    lon, lat = np.concatenate([z.lon for z in zones]), np.concatenate([z.lat for z in zones]); s = set(); bande = 'CDEFGHJKLMNPQRSTUVWXX'
    for zn in {int((lo + d + 180) // 6) + 1 for lo in lon for d in (-.7, 0, .7)}:
        for b in {bande[int((la + 80) // 8)] for la in lat}:
            X, Y = map(np.array, reprojeter('EPSG:4326', f'EPSG:{32600 + zn if lat.mean() >= 0 else 32700 + zn}', lon.tolist(), lat.tolist()))
            for x, y in zip(X, Y):
                for dx in (0, 9800):
                    for dy in (0, 9800):
                        c, r = int((x - dx) // 1e5), int((y + dy) // 1e5)
                        if 1 <= c <= 8: s.add(f"{zn}/{b}/{'ABCDEFGHJKLMNPQRSTUVWXYZ'[(zn - 1) % 3 * 8 + c - 1]}{'ABCDEFGHJKLMNPQRSTUV'[(r + (5 if zn % 2 == 0 else 0)) % 20]}")
    return sorted(s)

def scenes(cs, depuis, fin):
    """{jour: [(heure, adresse)]}, du plus récent au plus ancien"""
    mois = sorted({time.strftime('%Y/%-m', time.gmtime(t)) for t in range(int(depuis), int(fin) + J, J)}); par = {}
    def liste(q):
        x = lire_tout(f'{S2}/?list-type=2&delimiter=/&prefix=sentinel-s2-l2a-cogs/{q[0]}/{q[1]}/').decode(); return re.findall(r'<Prefix>(sentinel-s2-l2a-cogs/[^<]+/S2[^<]+)/</Prefix>', x)
    with ThreadPoolExecutor(12) as ex:
        for l in ex.map(liste, [(c, m) for c in cs for m in mois]):
            for p in l:
                n = p.split('/')[-1]; d = re.search(r'_(\d{8})_', n).group(1); t = time.mktime(time.strptime(d + 'UTC', '%Y%m%d%Z')) - time.timezone * 0
                if depuis - J <= t <= fin: par.setdefault(d, []).append(p)
    return dict(sorted(par.items(), reverse=True))

def jour(z, chemins, ex):
    """part de neige vue ce jour-là (non-nombre là où le sol est caché) et heure de la photo"""
    f = np.full((z.n, z.n), np.nan, 'f4'); heure = None
    def une(p):
        m = json.loads(lire_tout(f'{S2}/{p}/{p.split("/")[-1]}.json')); q = m['properties']
        lo = [c[0] for c in m['geometry']['coordinates'][0]] if m['geometry']['type'] == 'Polygon' else [-180, 180]; la = [c[1] for c in m['geometry']['coordinates'][0]] if m['geometry']['type'] == 'Polygon' else [-90, 90]
        if max(lo) < z.lon.min() or min(lo) > z.lon.max() or max(la) < z.lat.min() or min(la) > z.lat.max() or q.get('eo:cloud_cover', 0) > 85: return None
        with ThreadPoolExecutor(4) as e: scl, g, r, s = e.map(lambda b: z.lire(f'{S2}/{p}/{b[0]}.tif', b[1]), (('SCL', RS.mode), ('B03', RS.average), ('B04', RS.average), ('B11', RS.average)))
        return q, scl, g, r, s
    for u in ex.map(une, sorted(chemins, key=lambda p: (p.rsplit('_', 2)[0], p), reverse=True)):
        if not u: continue
        q, scl, g, r, s = u; dec = 0 if q.get('earthsearch:boa_offset_applied') or float(q.get('s2:processing_baseline', '5')) < 4 else 1000; vu = (g > 0) & (s > 0) & (scl > 0)
        if vu.sum() < 20: continue
        g, s = np.maximum(g - dec, 1), np.maximum(s - dec, 1); nua = np.isin(scl, (3, 8, 9, 10)); nua = nd.binary_dilation(nd.binary_opening(nua, iterations=1) if z.pas < 40 else nua, iterations=max(1, round(80 / z.pas)))
        nd_ = (g - s) / (g + s); fsc = np.clip((.5 * np.tanh(2.65 * nd_ - 1.42) + .5) / .88, 0, 1); fsc[(scl == 6) & (z.alt < 9000) & (nd_ > .2) & (g < 1200)] = 0  # eau
        fsc[(g < 250) & ~z.foret] = 0  # presque noir : ni neige, ni mesure sûre
        ok = vu & ~nua & np.isnan(f); f[ok] = fsc[ok]; h = time.mktime(time.strptime(q['datetime'][:19] + 'UTC', '%Y-%m-%dT%H:%M:%S%Z')); heure = max(heure or 0, h)
    return f, heure

def completer(z, f, hors=None):
    """forêt et points cachés : sol découvert le plus semblable (altitude, exposition), corrigé par les points découverts voisins"""
    ok = np.isfinite(f) & ~z.foret & (z.alt > 0) & ~(hors if hors is not None else False)
    if ok.sum() < 50: ok = np.isfinite(f) & (z.alt > 0)
    x, y = np.maximum(z.alt, 0) / 100, np.clip((z.nord + .4) / .1, 0, 8); M, C = (np.histogram2d(x[ok], y[ok], bins=(np.arange(-.5, 90), np.arange(-.5, 9)), weights=w)[0] for w in (f[ok].astype(float), None))
    large = [nd.gaussian_filter(q, 4, mode='nearest') for q in (M, C)]; M, C = (nd.gaussian_filter(q, (1.2, .9), mode='nearest') + .02 * l for q, l in zip((M, C), large)); loi = np.clip(nd.map_coordinates(M / (C + 1e-9), (x, y), order=1, mode='nearest'), 0, 1)
    ecart = np.where(ok, np.nan_to_num(f) - loi, 0); som = np.zeros(f.shape, 'f4'); poi = np.zeros_like(som)
    for c in (60, 200, 600):
        k = c / z.pas
        if k >= .7: p = nd.gaussian_filter(ok.astype('f4'), k); som += nd.gaussian_filter(ecart, k); poi += p
    est = np.clip(loi + som / (poi + .06), 0, 1); r = np.where(np.isfinite(f), f, est)
    return np.where(z.foret & ~(hors if hors is not None else False) & np.isfinite(f), .5 * est + .5 * np.minimum(1, np.nan_to_num(f) / .4), r).astype('f4')

def meteo_zone(z, pts, i):
    """température, neige et pluie de l'heure i à l'altitude de chaque point (gradient standard au-delà des trois altitudes)"""
    a = [p['alt'] for p in pts]; q = lambda k: np.interp(z.alt, a, [p[k][i] for p in pts]); T = q('temp') - .0065 * np.where(z.alt > a[-1], z.alt - a[-1], np.where(z.alt < a[0], z.alt - a[0], 0)); return T, q('neige_eau')

def avancer(z, e, pts, depuis, jusqua):
    """réserve d'eau e (mm) menée d'une heure à l'autre par la météo ; heures absentes : rien n'est supposé"""
    e = e.copy(); n = 0
    for i, t in enumerate(pts[0]['t']):
        if depuis < t <= jusqua: T, ne = meteo_zone(z, pts, i); e = np.maximum(0, e + ne - fonte(t) * np.maximum(0, T)); n += 1
    return e, n
