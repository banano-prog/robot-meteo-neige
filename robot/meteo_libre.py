#!/usr/bin/env python3
"""python robot/meteo_libre.py points.json sortie.json : météo des 72 dernières heures, utilisable pour vendre.

Source : modèle AROME de Météo-France, lu dans le dépôt public d'Open-Meteo sur Amazon (s3://openmeteo, licence CC BY 4.0 :
usage commercial permis en citant la source). Ni clé, ni compte, ni passage par le service api.open-meteo.com, réservé au non commercial.
Entrée : {"station": [{"lat":, "lon":, "alt":}, …], …} ; sortie : même forme que sourceMeteo() de web/meteo.js, station par station.
omfiles est sous GPL-2.0 : outil à part, à ne jamais copier dans la carte vendue."""
import json, sys, time, urllib.request, numpy as np, fsspec
from concurrent.futures import ThreadPoolExecutor
from omfiles import OmFileReader
H, PASSE = 3600, 72
FS = fsspec.filesystem('s3', anon=True, client_kwargs={'region_name': 'us-west-2'}, default_block_size=65536, default_cache_type='none')
# grille : dossier, premier point, pas, nombre de colonnes, heures par fichier
FIN = ('meteofrance_arome_france_hd', 37.5, -12., .01, 2801, 108, 3600); QUART = ('meteofrance_arome_france_hd_15min', *FIN[1:5], 48, 900); NEIGE = ('meteofrance_arome_france0025', 37.5, -12., .025, 1121, 108, 3600)
# épaisseur de neige au sol (sert seulement sans relevé de la station) : la plus grande des deux, comme avant. Pas de temps en secondes à la fin
SOLS = [('italia_meteo_arpae_icon_2i', 33.7, 3., (.02, .025), 761, 96, 3600), ('ecmwf_ifs025', -90., -180., .25, 1440, 104, 10800)]
# secours si AROME s'arrête : modèle italien à 2 km, puis modèle européen mondial. Toutes les valeurs viennent alors du même modèle
SECOURS = [('ItaliaMeteo', SOLS[0]), ('ECMWF', SOLS[1])]
def essayer(g, f):  # morceau pas encore publié (prévision trop lointaine) : trou
    try: return ouvrir(g, f)
    except FileNotFoundError: return None
ouvrir = lambda g, f: OmFileReader.from_fsspec(FS, f'openmeteo/data/{g[0]}/{f}.om')

def case(relief, g, p):
    """case du modèle : la plus proche, ou si son altitude est à plus de 100 m du vrai point, la voisine la plus ressemblante (une case d'éloignement compte comme 50 m d'écart)"""
    pas = g[3] if isinstance(g[3], tuple) else (g[3], g[3])
    if not (1 <= round((p['lat'] - g[1]) / pas[0]) < relief.shape[0] - 1 and 1 <= round((p['lon'] - g[2]) / pas[1]) < relief.shape[1] - 1): return None  # hors de la zone du modèle
    i, j = round((p['lat'] - g[1]) / pas[0]), round((p['lon'] - g[2]) / pas[1]); a = np.array(relief[i - 1:i + 2, j - 1:j + 2], float); I, J = np.mgrid[i - 1:i + 2, j - 1:j + 2]; e = np.hypot(I - (p['lat'] - g[1]) / pas[0], J - (p['lon'] - g[2]) / pas[1]); d = np.abs(a - p['alt']) + 50 * e; d[~(a > -900)] = 9e9
    k, l = (1, 1) if abs(a[1, 1] - p['alt']) <= 100 else np.unravel_index(np.argmin(d), d.shape); return i - 1 + k, j - 1 + l, float(a[k, l])

def mouille(T, hr):
    """température du thermomètre mouillé (Stull, 2011, J. Appl. Meteorol. Climatol. 50, 2267) : un flocon qui fond refroidit l'air, il neige donc au-dessus de 0 °C quand l'air est sec"""
    h = np.clip(hr, 5, 99); return np.minimum(T, T * np.arctan(.151977 * np.sqrt(h + 8.313659)) + np.arctan(T + h) - np.arctan(h - 1.676331) + .00391838 * h ** 1.5 * np.arctan(.023101 * h) - 4.686035)

def hauteur_neuve(T, eau):
    """cm de neige neuve pour des mm d'eau : densité selon l'air (Hedstrom et Pomeroy, 1998, Hydrol. Process. 12, 1611), 75 kg/m3 à -5 °C, 119 à 0 °C, plus lourde au-dessus"""
    return eau * 100 / (67.92 + 51.25 * np.exp(np.clip(T, -25, 2) / 2.59))

def phase(T, pr, sw, hr=None):
    """pluie et neige (mm d'eau) : les deux viennent de grilles différentes du modèle, qui peuvent se contredire. Le total ne change pas ; le partage suit l'air au vrai point :
    tout en neige à 0 °C ou moins, au moins la moitié à 1 °C (seuil moyen mesuré par Jennings et al., 2018, Nature Communications 9, 1148), plus de neige à 4 °C ou plus. Entre les deux, le modèle décide."""
    tot = np.maximum(pr, sw); part = None if hr is None else 1 / (1 + 6.99e-5 * np.exp(2 * (mouille(T, hr) + 3.97)))  # part de neige selon le thermomètre mouillé (Wang et al., 2019, Geophys. Res. Lett. 46, 13825)
    eau = np.clip(sw, tot * np.clip((2 - T) / 2, 0, 1), tot * np.clip((4 - T) / 2, 0, 1)); eau = eau if part is None else np.where(np.isfinite(part), tot * part, eau); return tot - eau, eau

def lire_pas(m, g, k): return m[k // g[5]][k % g[5]] if k // g[5] in m else np.nan

def lire(stations, fin=None, apres=0, secours=None):
    """valeurs heure par heure jusqu'à l'heure fin (en secondes, maintenant par défaut), plus « apres » heures de prévision"""
    fin = int(fin or time.time()) // H * H; t = [fin + k * H for k in range(-PASSE, apres + 1)]; nom_, S_ = secours or ('Météo-France', None); morceaux = lambda g: sorted({(x + d) // g[6] // g[5] for x in t for d in ((0, g[6]) if g[6] > H else (0,))}); pts = [(s, k, p) for s, l in stations.items() for k, p in enumerate(l)]
    champs = [(QUART, 'temperature_2m'), (FIN, 'precipitation'), (QUART, 'wind_gusts_10m'), (NEIGE, 'snowfall_water_equivalent'), *[(g, 'snow_depth') for g in SOLS]]; G = [FIN, NEIGE, *SOLS]
    if not S_: champs += [(FIN, 'relative_humidity_2m')]
    if apres and not S_: champs += [(FIN, 'temperature_2m'), (FIN, 'wind_gusts_10m')]  # au-delà des quarts d'heure publiés, le même modèle heure par heure
    if S_: champs = [(S_, v) for v in ('temperature_2m', 'precipitation', 'wind_gusts_10m', 'snowfall_water_equivalent')] + [(g, 'snow_depth') for g in SOLS]; G = SOLS
    for g in (S_,) if S_ else (FIN, QUART, NEIGE):  # un modèle peut être arrêté sans prévenir : plus de 15 h sans nouveau calcul, on n'écrit rien
        if fin > time.time() - 2 * H and time.time() - json.load(urllib.request.urlopen(f'https://openmeteo.s3.amazonaws.com/data/{g[0]}/static/meta.json', timeout=30))['last_run_initialisation_time'] > (24 if S_ else 15) * H: raise RuntimeError(g[0] + ' : modèle plus mis à jour')
    with ThreadPoolExecutor(24) as ex:
        rel = dict(zip((g[0] for g in G), ex.map(lambda g: ouvrir(g, 'static/HSURF'), G)))
        cas = {(g[0], s, k): f for g in G for (s, k, p) in pts for f in [ex.submit(case, rel[g[0]], g, p)]}; cas = {q: f.result() for q, f in cas.items()}
        fic = {(g[0], v, c): ex.submit(essayer, g, f'{v}/chunk_{c}') for g, v in champs for c in morceaux(g)}; fic = {q: f.result() for q, f in fic.items()}
        def serie(g, v, s, k):
            if cas[FIN[0] if g is QUART else g[0], s, k] is None: return np.full(len(t), np.nan)
            i, j, _ = cas[FIN[0] if g is QUART else g[0], s, k]; m = {}
            for c in morceaux(g):
                r = fic[g[0], v, c]
                if r is None: m[c] = np.full(g[5], np.nan); continue
                m[c] = np.array(r[i:i + 1, j:j + 1, :] if len(r.shape) == 3 else r[i * g[4] + j:i * g[4] + j + 1, :], float).ravel()
            u = np.array([m[x // g[6] // g[5]][x // g[6] % g[5]] for x in t])
            if g[6] <= H or v == 'snow_depth': return u
            if v in ('precipitation', 'snowfall_water_equivalent'): return np.array([lire_pas(m, g, -(-x // g[6])) for x in t]) * H / g[6]  # cumul de 3 heures réparti sur les 3 heures qu'il couvre
            w = np.array([x % g[6] / g[6] for x in t]); return u * (1 - w) + np.array([lire_pas(m, g, x // g[6] + 1) if x % g[6] else 0 for x in t]) * w
        val = {(g[0] if v == 'snow_depth' else 'suite_' + v if g is FIN and v not in ('precipitation', 'relative_humidity_2m') else v, s, k): ex.submit(serie, g, v, s, k) for g, v in champs for (s, k, p) in pts}; val = {q: f.result() for q, f in val.items()}
    sortie = {}
    for s, k, p in pts:
        V = lambda v: np.where(np.isfinite(val[v, s, k]), val[v, s, k], val['suite_' + v, s, k]) if ('suite_' + v, s, k) in val else val[v, s, k]
        T, pr, sw, ra, so = V('temperature_2m') + (cas[(S_ or FIN)[0], s, k][2] - p['alt']) * .0065, V('precipitation'), V('snowfall_water_equivalent'), V('wind_gusts_10m') * 3.6, np.fmax(*(V(g[0]) for g in SOLS))
        for nom, a, lo, hi in (('température', T, -60, 50), ('précipitations', pr, 0, 200), ('neige', sw, 0, 200), ('rafales', ra, 0, 350)):
            if not (np.isfinite(a).all() and a.min() >= lo - .01 and a.max() <= hi): raise RuntimeError(f'{s} : {nom} incomplète ou impossible')
        pl, sw = phase(T, pr, sw, None if S_ else V('relative_humidity_2m'))
        r = lambda a, n=1: [round(float(x) + 0., n) for x in a]
        sortie.setdefault(s, {'source': nom_, 'simule': False, 'fige': False, 'heure': fin * 1000, 'points': []})['points'].append({'t': [x * 1000 for x in t], 'temp': r(T), 'pluie': r(pl, 2), 'neige': r(hauteur_neuve(T, sw), 2), 'eau': r(sw, 2), 'hauteur': [None if not np.isfinite(x) else round(float(x) * 100, 1) for x in so], 'rafales': r(ra)})
    return sortie

def lire_sur(stations, fin=None, apres=36):
    """Météo-France d'abord, un modèle de secours complet sinon"""
    fautes = []
    for sec in (None, *SECOURS):
        try: o = lire(stations, fin, apres, sec); o['_fautes'] = fautes; return o
        except Exception as e: fautes.append(f'{(sec or ("Météo-France",))[0]} : {type(e).__name__} {e}'[:200])
    raise RuntimeError(' ; '.join(fautes))

if __name__ == '__main__':
    d = time.time(); o = lire(json.load(open(sys.argv[1]))); json.dump(o, open(sys.argv[2], 'w'), separators=(',', ':')); print(len(o), 'station(s) en', round(time.time() - d, 1), 's')
