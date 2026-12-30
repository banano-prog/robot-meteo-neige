# Robot météo et neige

Toutes les 4 heures, ce robot écrit deux fichiers lus par une carte 3D de station de ski :

- `direct.json` : météo des 72 dernières heures et des 36 prochaines, à trois altitudes, et part de neige de chaque piste ;
- `neige.webp` : neige au sol.

Il tourne seul chez GitHub (`.github/workflows/direct.yml`), sans clé ni compte.

Sources : AROME de Météo-France (Licence ouverte), lu dans le dépôt public d'Open-Meteo ([Weather data by Open-Meteo.com](https://open-meteo.com/), CC BY 4.0) ; données Copernicus Sentinel-2 modifiées ; Copernicus DEM ; ESA WorldCover ; tracés © contributeurs OpenStreetMap (ODbL).

Ce n'est ni un bulletin de station, ni une information d'avalanche.
