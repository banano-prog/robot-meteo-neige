#!/usr/bin/env python3
"""python robot/robot.py [dossier du site] : écrit direct.json (météo et enneigement) et neige.webp (part de neige au sol), à côté de la page.

Lancé tout seul toutes les 4 heures par .github/workflows/direct.yml. Rien à payer, ni clé, ni compte, ni ordinateur allumé.
Chaque partie est contrôlée avant d'être écrite ; si une source est en panne, l'ancienne valeur reste, avec sa date."""
import hashlib, io, json, os, sys, time, traceback, numpy as np
from PIL import Image
from scipy import ndimage as nd
ICI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ICI); SITE = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(ICI)
import couche as C, meteo_libre as M, neige_satellite as N
H, J, NP = 3600, 86400, 512; iso = lambda t: time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t)); chemin = lambda f: os.path.join(ICI, f)
def lu(f, d=None):
    try: return json.load(open(f, encoding='utf8'))
    except (OSError, ValueError): return d
def ecrire(f, o):
    b = o if isinstance(o, bytes) else json.dumps(o, ensure_ascii=False, separators=(',', ':')).encode(); open(f + '.neuf', 'wb').write(b); os.replace(f + '.neuf', f)

ST = json.load(open(chemin('station.json'), encoding='utf8')); PTS = ST['meteo']; FJ = os.path.join(SITE, 'direct.json'); FI = os.path.join(SITE, 'neige.webp')
REGLES = C.regler(ST); AN0 = 1735689600  # les jours de photo sont comptés depuis le 1er janvier 2025

def meteo():
    o = M.lire_sur({'s': PTS}); f = o['_fautes']; s = o['s']; s['points'] = [{k: v for k, v in p.items()} for p in s['points']]
    for p in s['points']:
        n = len(p['t'])
        if n != M.PASSE + 37 or any(len(p[k]) != n for k in ('temp', 'pluie', 'neige', 'rafales', 'hauteur', 'eau')): raise RuntimeError('météo incomplète')
    if f: print('météo de secours :', f)
    return s

def histoire(met):
    """heures passées, gardées 50 jours : elles servent à faire vivre la neige entre deux photos"""
    h = {int(k): v for k, v in lu(chemin('histoire.json'), {}).items()}; fin = met['heure'] // 1000
    if 'eau' not in met['points'][0]: return h  # météo en panne : les heures déjà connues suffisent, les photos du satellite continuent d'arriver
    for i, t in enumerate(met['points'][0]['t']):
        if t // 1000 <= fin: h[t // 1000] = [[p['temp'][i], p['eau'][i], p['hauteur'][i]] for p in met['points']]
    h = {k: h[k] for k in sorted(h) if k > fin - 50 * J}; ecrire(chemin('histoire.json'), {str(k): v for k, v in h.items()}); return h

class Neige:
    def __init__(s, h):
        s.h = h; s.t = sorted(h); s.fin = s.t[-1]; s.pts = [{'alt': p['alt'], 't': s.t, 'temp': [h[t][k][0] for t in s.t], 'neige_eau': [h[t][k][1] for t in s.t]} for k, p in enumerate(PTS)]
        s.Z = [N.Zone(ST['geo'], *c, NP) for c in ST['carres']]; s.fonds(); s.pistes()
    def fonds(s):
        f = chemin('fond.npz'); cle = hashlib.md5(json.dumps([ST['geo'], ST['carres'], NP]).encode()).hexdigest()
        try:
            d = np.load(f)
            if str(d['cle']) != cle: raise ValueError
            for k, z in enumerate(s.Z): z.alt, z.foret, z.nord = d[f'a{k}'].astype('f4'), d[f'f{k}'], d[f'n{k}'].astype('f4') / 100
        except (OSError, KeyError, ValueError):
            with N.ThreadPoolExecutor(3) as ex: list(ex.map(lambda z: z.fond(), s.Z))
            if any((z.alt <= 0).mean() > .5 for z in s.Z): raise RuntimeError('altitudes illisibles')
            np.savez_compressed(f, cle=cle, **{f'a{k}': z.alt.astype('i2') for k, z in enumerate(s.Z)}, **{f'f{k}': z.foret for k, z in enumerate(s.Z)}, **{f'n{k}': (z.nord * 100).astype('i1') for k, z in enumerate(s.Z)})
    def pistes(s):
        """un point tous les 5 m le long de chaque piste"""
        P = []
        for i, p in enumerate(ST['pistes']):
            for l in p['s']:
                q = np.array(l, float); L = np.r_[0, np.cumsum(np.hypot(*np.diff(q[:, :2], axis=0).T))]
                if len(q) > 1 and L[-1] > 5: u = np.arange(0, L[-1], 5.); P.append(np.c_[[np.interp(u, L, q[:, k]) for k in range(3)]].T.tolist() and np.c_[np.interp(u, L, q[:, 0]), np.interp(u, L, q[:, 1]), np.interp(u, L, q[:, 2]), np.full(len(u), i)])
        s.p = np.vstack(P); z = s.Z[0]; s.pz = type('P', (), {'alt': s.p[:, 2]}); s.i = np.clip(((s.p[:, 1] - z.z) / z.pas).astype(int), 0, NP - 1); s.j = np.clip(((s.p[:, 0] - z.x) / z.pas).astype(int), 0, NP - 1)
        m = np.ones((NP, NP), bool); num = np.zeros((NP, NP), int); m[s.i, s.j] = False; num[s.i, s.j] = np.arange(len(s.p)); d, (a, b) = nd.distance_transform_edt(m, return_indices=True); s.pd = d * z.pas; s.pn = num[a, b]
        for z in s.Z: z.hors = np.zeros((NP, NP), bool)
        s.Z[0].hors = s.pd < 28  # neige damée ou de culture : ne dit rien du terrain autour
    def reserve(s, f, alt, t, damee=False):
        """part de neige vue -> réserve d'eau (mm). Sol tout blanc : hauteur des modèles à cette altitude, au moins 40 mm ; neige damée (500 kg/m3) d'au moins 20 cm : 100 mm"""
        k = min(range(len(s.t)), key=lambda i: abs(s.t[i] - t)); hm = np.interp(alt, [p['alt'] for p in PTS], [(v[2] or 0) * 3. for v in s.h[s.t[k]]]); return np.where(f >= .92, np.maximum(hm, 100 if damee else 40), np.where(damee & (f > .6), 90 * f, N.eau(f))).astype('f4')
    def autour(s, t0):
        """part de neige du terrain naturel à moins de 80 m, pour chaque point de piste"""
        z = s.Z[0]; w = ~z.hors; lisse = lambda a: nd.gaussian_filter(a, 80 / z.pas)
        return (lisse(np.where(w, t0, 0)) / np.maximum(lisse(w.astype('f4')), .02))[s.i, s.j]
    def couche(s, etat, q, ok, tour, t):
        """photo du moment t : met à jour la couche skiable (es, mm d'eau), sa preuve (pr) et le jour de la photo (jo)"""
        alt = s.p[:, 2]; h = s.h[min(s.t, key=lambda x: abs(x - t))]
        modele = np.interp(alt, [p['alt'] for p in PTS], [v[2] or 0 for v in h])
        neuve, _ = N.avancer(s.pz, np.zeros_like(alt), s.pts, t - 10 * J, t)
        avant = None
        if 'es' in etat:  # réserve d'avant la photo, menée jusqu'à elle plutôt que jusqu'à maintenant : au plus prudent, sans les chutes suivantes
            suite, _ = N.avancer(s.pz, np.zeros_like(alt), s.pts, t, s.fin)
            avant = np.maximum(0, etat['es'] - suite), etat['pr']
        mm, preuve = C.depart(q, tour, neuve, modele, N.eau(q), avant, REGLES)
        mm, _ = N.avancer(s.pz, mm, s.pts, t, s.fin); jour = (t - AN0) / J
        if avant is None:  # points jamais vus : rien n'est prouvé, rien n'est annoncé
            etat['es'], etat['pr'], etat['jo'] = (np.zeros(len(alt), 'f4') for _ in range(3))
        for cle, v in (('es', mm), ('pr', preuve), ('jo', jour)): etat[cle] = np.where(ok, v, etat[cle]).astype('f4')
    def suivre(s):
        z0 = s.Z[0]; etat = {}; info = {'faits': [], 'photos': {}, 'jusqua': 0}; f = chemin('etat.npz')
        try: d = np.load(f); etat = {k: d[k].astype('f4') / 10 for k in d.files if k != 'info'}; info = json.loads(str(d['info']))
        except (OSError, KeyError, ValueError): pass
        s.neuf = neuf = len(etat) != len(s.Z) + 4 or info.get('cle') != [ST['carres'], len(s.p)]
        if neuf: etat = {}; info = {'faits': [], 'photos': {}, 'jusqua': 0, 'cle': [ST['carres'], len(s.p)]}
        else:
            for k, z in [*((f'e{k}', z) for k, z in enumerate(s.Z)), ('ep', s.pz), ('es', s.pz)]: etat[k], _ = N.avancer(z, etat[k], s.pts, info['jusqua'], s.fin)
        jours = N.scenes(N.carres(s.Z), s.fin - N.RECUL * J, time.time()); lues = []
        with N.ThreadPoolExecutor(int(os.environ.get('ROBOT_FILS', 8))) as ex:  # moins de fils = moins de mémoire : 1,5 Go à 8, 0,9 Go à 2
            if neuf: man = [np.ones((NP, NP), bool) for _ in s.Z]
            for d, l in jours.items():  # du plus récent au plus ancien
                cle = d + ':' + str(len(l))
                if cle in info['faits'] or (not neuf and d < min((q[:8] for q in info['faits']), default='0')): continue
                vues = []
                for k, z in enumerate(s.Z):
                    if neuf and man[k].mean() < .01: vues.append(None); continue
                    v, t = N.jour(z, l, ex); vues.append(None if t is None else (v, t))
                    if neuf and t: man[k] &= np.isnan(v)
                lues.append((cle, vues)); info['faits'].append(cle); print('photo du', d, [None if v is None else f'{np.isfinite(v[0]).mean():.0%} vu' for v in vues])
                if neuf and all(m.mean() < .01 for m in man): break
        for cle, vues in reversed(lues):  # du plus ancien au plus récent : chaque photo remplace le calcul là où elle voit le sol
            for k, v in enumerate(vues):
                if v is None: continue
                (F, t), z = v, s.Z[k]
                if np.isfinite(F[~z.foret]).mean() < .02: continue
                G = F.copy(); G[(s.pd < 11) if k == 0 else z.hors] = np.nan; C_ = N.completer(z, G, z.hors); vu = np.isfinite(F); e, _ = N.avancer(z, s.reserve(C_, z.alt, t), s.pts, t, s.fin); ek = f'e{k}'
                etat[ek] = np.where(vu, e, etat[ek]) if ek in etat else e
                if k == 0:
                    a = np.nan_to_num(F, nan=-1); q = nd.maximum_filter(a, 3)[s.i, s.j]; ok = (a[s.i, s.j] >= 0); e, _ = N.avancer(s.pz, s.reserve(q, s.p[:, 2], t, True), s.pts, t, s.fin)
                    if 'ep' not in etat: ring = N.part(etat['e0'])[s.i, s.j]; etat['ep'] = s.reserve(ring, s.p[:, 2], t)
                    s.couche(etat, q, ok, s.autour(C_), t); etat['ep'] = np.where(ok, e, etat['ep']); info['photos'][str(int(t))] = round(float(ok.mean()), 3)
                    if ok.mean() > .5: info['photo'] = max(info.get('photo', 0), t)
        if len(etat) != len(s.Z) + 4 or 'photo' not in info: raise RuntimeError('aucune photo satellite dégagée')
        info['jusqua'] = s.fin; info['faits'] = sorted(info['faits'])[-80:]; info['photos'] = dict(sorted(info['photos'].items())[-20:]); s.etat, s.info = etat, info
        s.sauver = lambda: np.savez_compressed(f, info=json.dumps(info), **{k: np.clip(v * 10, 0, 65535).astype('u2') for k, v in etat.items()})
    def part(s, c, z):
        """part de sol blanc : la plus grande entre la vieille neige (qui s'en va par plaques) et la neige tombée depuis la photo, moins sa fonte.
        Une chute blanchit l'herbe d'un coup : tanh(hauteur / 2,5 z0), z0 = 1 cm, neige neuve à 100 kg/m3 (Niu et Yang, 2007, J. Geophys. Res. 112, D21101). 1 cm : 38 %, 3 cm : 83 %, 5 cm : 96 %."""
        neuf, _ = N.avancer(z, np.zeros_like(s.etat[c]), s.pts, max(s.info['photo'], s.fin - 20 * J), s.fin); return np.maximum(N.part(s.etat[c]), np.tanh(neuf / 2.5)).astype('f4')  # 1 mm d'eau = 1 cm de neige neuve
    def image(s):
        t = [s.part(f'e{k}', q) for k, q in enumerate(s.Z)]; z = s.Z[0]; brut = s.part('ep', s.pz)
        ring = s.autour(t[0])
        # ruban de neige isolé au milieu de l'herbe : couche étroite et mince, la photo (points de 10 m) ne voit pas les touffes et les cailloux qui percent
        fin = np.minimum(brut, .80 + .20 * ring); s.brut, s.ring = brut, ring; pl = nd.gaussian_filter(np.where(s.pd < 90, fin[s.pn], .9), 6 / z.pas)
        c = [t[0], pl, *t[1:]]; assert len(c) == 4 and all(np.isfinite(q).all() for q in c); a = np.vstack([np.hstack(c[:2]), np.hstack(c[2:])]); b = io.BytesIO(); Image.fromarray(np.round(a * 255).astype('u1'), 'L').convert('RGB').save(b, 'WEBP', quality=46, method=6); s.a = a; return b.getvalue()
    def resume(s):
        r = {}; age = s.fin / J - AN0 / J - s.etat['jo']
        for i, p in enumerate(ST['pistes']):
            k = s.p[:, 3] == i
            if k.any() and p['n'] not in r: k = np.isin(s.p[:, 3], [j for j, q in enumerate(ST['pistes']) if q['n'] == p['n']]); r[p['n']] = [round(float(s.brut[k].mean()) * 100), round(float(s.ring[k].mean()) * 100), *C.juger(s.etat['es'][k], s.etat['pr'][k], age[k], REGLES)]
        z = s.Z[0]; t = s.part('e0', z); lim = {}
        for n, m in (('soleil', z.nord < -.12), ('ombre', z.nord > .12)):
            m = m & ~z.foret & ~z.hors; b = np.arange(z.alt.min() // 50 * 50, z.alt.max(), 50); v = [t[m & (z.alt >= a) & (z.alt < a + 50)] for a in b]; v = [float(q.mean()) if len(q) > 30 else np.nan for q in v]; ok = [a for a, q in zip(b, v) if np.isfinite(q) and q < .5]; lim[n] = int(ok[-1] + 50) if ok else int(b[0])
        return {'carres': ST['carres'], 'photo': int(s.info['photo'] * 1000), 'jusqua': int(s.fin * 1000), 'pistes': r, 'couche': {k: REGLES[k] for k in ('seuil_base_cm', 'seuil_herbe_cm')}, 'limite': lim, 'niveaux': [round(float(t[(np.abs(z.alt - p['alt']) < 60) & ~z.hors].mean()) * 100) for p in PTS]}

def main():
    d = time.time(); vieux = lu(FJ, {}) or {}; o = {'version': 1, 'meteo': vieux.get('meteo'), 'neige': vieux.get('neige')}; mal = []
    try: o['meteo'] = meteo(); print('météo', o['meteo']['source'], iso(o['meteo']['heure'] / 1000), round(time.time() - d, 1), 's')
    except Exception as e: mal.append(f'météo : {e}'); traceback.print_exc()
    try:
        if not o['meteo']: raise RuntimeError('pas de météo')
        n = Neige(histoire(o['meteo'])); n.suivre(); im = n.image(); r = n.resume(); a = np.asarray(Image.open(io.BytesIO(im)).convert('L')) / 255.
        if a.shape != (2 * NP, 2 * NP) or abs(a - n.a).mean() > .03: raise RuntimeError('image de neige abîmée')
        try: e = np.asarray(Image.open(FI).convert('L')) / 255.; ecart = float(abs(a - e).mean()) if e.shape == a.shape else 1.
        except OSError: ecart = 1.
        if ecart > .006 or not vieux.get('neige'): ecrire(FI, im); n.sauver(); r['image'] = hashlib.md5(im).hexdigest()[:10]; r['octets'] = len(im)
        else: r.update({k: vieux['neige'][k] for k in ('image', 'octets') if k in vieux['neige']})
        if n.neuf or (vieux.get('neige') or {}).get('photo') != r['photo'] or not os.path.exists(chemin('etat.npz')): n.sauver()
        o['neige'] = r; print('neige', {k: v for k, v in r.items() if k != 'pistes'}, 'changement', round(ecart, 4), round(time.time() - d, 1), 's')
    except Exception as e: mal.append(f'neige : {e}'); traceback.print_exc()
    if o['meteo']: o['fait'] = int(time.time() * 1000) if not mal else vieux.get('fait', int(time.time() * 1000)); o['pannes'] = mal
    for p in (o['meteo'] or {}).get('points', []): p.pop('eau', None)
    if o['meteo']: ecrire(FJ, o)
    print('terminé en', round(time.time() - d, 1), 's', mal or 'sans panne'); sys.exit(1 if len(mal) == 2 or not o['meteo'] else 0)
if __name__ == '__main__': main()
