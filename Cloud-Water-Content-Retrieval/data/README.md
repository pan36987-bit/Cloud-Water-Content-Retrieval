# Preparing external observations

The article studies Lindenberg (2025), with Munich and Juelich transfer tests.
The supplied configs select January 1-14 for correction and February 27-March 2
for small retrieval checks; these are not the recovered annual sample IDs.

Download native IWC, scaled-adiabatic LWC, MIRA-35 reflectivity and thermodynamic
MWR NetCDF files from [ACTRIS Cloudnet](https://cloudnet.fmi.fi/). Review source
instrument, version, units and licence for each file; retain the portal identifiers.
The [catalogue API](https://docs.cloudnet.fmi.fi/api/data-portal.html) can be queried:

```bash
python -m data_processing.catalog --site lindenberg --from-date 2025-02-27 --to-date 2025-03-02 --product iwc --output data/processed/iwc_catalogue.json
```

Store files in `data/raw/<site>/<iwc|lwc|radar|mwr>/`, with one intended version
per day. Use `juelich` as the portal site ID. Generated CSVs go in `data/processed/`.
Native water content is kg m-3, converted to g m-3; temperature is K, humidity
percent, reflectivity dBZ and height metres above MSL (also stored as km).
Matching uses nearest native time/height within 60 s and 30 m without interpolation.

Obtain Lindenberg station 10393 soundings from the
[University of Wyoming archive](https://weather.uwyo.edu/upperair/sounding.shtml).
Prepare CSV columns `datetime`, `HGHT`, `TEMP`, `RELH`; use explicit UTC launches.
For a source table in metres and degrees Celsius, convert it with:

```bash
python -m data_processing.sondes --input data/raw/lindenberg/sounding/january.csv --temperature-unit C --height-unit m --output data/raw/lindenberg/sounding/sounding_10393_2025_01_by_obs.xlsx
```

The workbook uses HGHT in km MSL, TEMP in K and RELH in percent. Set source units
correctly; do not apply this Celsius conversion to Kelvin values. Follow the main
README for extraction, correction and matching. The bundled example is a separate,
attributed public dataset and does not contain sounding correction observations.
