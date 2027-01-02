"""Couche skiable : un sol blanc n'est pas une piste skiable.

Le satellite dit si le sol est blanc, jamais l'épaisseur. Ici, une ESTIMATION prudente en cm de neige tassée,
et un drapeau « fine » dès que la couche est trop mince ou que rien ne la prouve. Ce n'est pas une mesure.

Ce que disent les sources (relevées le 2 janvier 2027 ; le choix des seuils reste à valider par les pisteurs) :
- minimum pour skier : 100 kg d'eau par m2, soit 20 cm de neige damée à 500 kg/m3, seuil des études sur les stations des Alpes
  françaises (Spandre et al., 2019, Scientific Reports 9, 8043, https://www.nature.com/articles/s41598-019-44068-8) ;
- 30 cm suffisent en général au ski alpin, 50 cm sont bons, jusqu'à 1 m sur une piste caillouteuse
  (agence allemande de l'environnement, indicateur TOU-I-2, https://umweltbundesamt.de/print/110218) ;
- les exploitants français interrogés gardent au moins 40 cm, 60 cm en février
  (Spandre et al., 2016, J. Outdoor Recreation and Tourism, https://www.umr-cnrm.fr/IMG/pdf/63-2016-spandre-jort.pdf) ;
- neige neuve : 100 kg/m3 en moyenne (Universalis, densité du manteau neigeux). Damée à 500 kg/m3, 10 cm neufs font 2 cm de couche.
"""
import numpy as np

# Tous les seuils sont ici. Une station règle les siens dans station.json : "couche": {"seuil_herbe_cm": 40, …}
REGLAGES = {
    'densite_damee': 500.,     # kg/m3, neige travaillée
    'seuil_base_cm': 20,       # couche suffisante là où une sous-couche est prouvée : minimum des études, à relever si le sol a des cailloux
    'seuil_herbe_cm': 30,      # couche suffisante là où aucune sous-couche n'est prouvée
    'blanc': .92,              # part de neige à partir de laquelle un point de la photo est dit blanc
    'presque_blanc': .75,      # entre les deux, la réserve monte peu à peu : un carré de 10 m mord souvent sur le bord de la piste
    'autour_nu': .5,           # sol voisin moins blanc que cela : la neige de la piste est travaillée, pas une simple chute
    'base_travaillee_cm': 15,  # ruban blanc au milieu de l'herbe : hypothèse, volontairement sous le seuil, donc jamais suffisante seule
    'part_modele': .7,         # la hauteur des modèles est la plus grande des deux : on n'en garde que 70 %
    'densite_sol': 300.,       # kg/m3, neige naturelle en place depuis quelques jours
    'centile': 20,             # la hauteur annoncée est dépassée sur 80 % de la piste
    'part_prouvee': .8,        # part de la piste qui doit avoir une sous-couche prouvée
    'photo_jours': 21,         # au-delà, la photo ne prouve plus rien
}

def regler(station):
    """réglages communs, puis ceux de la station ; un nom inconnu est une faute de frappe : on s'arrête"""
    propres = station.get('couche', {})
    inconnus = set(propres) - set(REGLAGES)
    if inconnus:
        raise ValueError(f'réglages de couche inconnus : {sorted(inconnus)}')
    return {**REGLAGES, **propres}

def depart(vu, autour, neuve, modele_cm, eau_vue, avant, r):
    """Ce qu'une photo apprend, point par point : (réserve skiable en mm d'eau, 1 si sous-couche prouvée).

    vu, autour : part de neige sur la piste et à côté ; neuve : mm tombés peu avant la photo et encore là ;
    modele_cm : hauteur des modèles ; eau_vue : mm d'eau pour la part de neige vue ; avant : (réserve, preuve) ou None."""
    blanc = vu >= r['blanc']
    poids = np.clip((vu - r['presque_blanc']) / (r['blanc'] - r['presque_blanc']), 0, 1)
    travaillee = autour < r['autour_nu']
    # 1 mm d'eau neuve suffit à blanchir l'herbe à 38 % : au-delà, le blanc peut venir de la dernière chute et ne prouve rien
    douteuse = (poids > 0) & ~travaillee & (neuve >= 1)
    preuve = (blanc & ~douteuse).astype('f4')
    modele = modele_cm * r['part_modele'] * r['densite_sol'] / 100
    plancher = np.where(travaillee, r['base_travaillee_cm'] * r['densite_damee'] / 100, eau_vue)
    mm = poids * np.maximum(modele, plancher) + (1 - poids) * eau_vue
    # blanc dû à une chute : la photo n'apprend rien. On garde ce qu'on savait, sinon les modèles, sans preuve
    connu, su = avant if avant is not None else (np.maximum(modele, neuve), 0)
    mm, preuve = np.where(douteuse, connu, mm), np.where(douteuse, su, preuve)
    return mm.astype('f4'), preuve.astype('f4')

def juger(mm, preuve, age_jours, r):
    """(cm, fine) d'une piste : cm = entier arrondi vers le bas, fine = 1 si trop mince ou non prouvée"""
    cm = int(np.percentile(mm, r['centile']) * 100 / r['densite_damee'])
    prouvee = np.mean((preuve > .5) & (age_jours <= r['photo_jours'])) >= r['part_prouvee']
    return cm, int(cm < (r['seuil_base_cm'] if prouvee else r['seuil_herbe_cm']))
