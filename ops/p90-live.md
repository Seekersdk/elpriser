# Parallel P90-evaluering på AI-serveren

På AI-serveren kører `ems-p90-shadow.timer` ved minut 02, 12, 22, 32, 42 og 52. Arbejdsmappen er `/srv/ems-dk1-lab/chronos-annual`. Jobbet følger den daglige D−2-udstedelse fra Chronos-vejr og Chronos-restlast. Begge skal være til stede. En genkørsel samme dag bruger den allerede arkiverede udstedelse. Hvis kilden kommer efter udstedelsesdøgnet, optages den ikke bagefter som en liveprognose.

Læs aktuel status fra Windows med [p90-live-status.ps1](p90-live-status.ps1). På AI-serveren kan status også hentes direkte.

```sh
cd /srv/ems-dk1-lab/chronos-annual
../.venv/bin/python -m scripts.live_p90_shadow status
```

- `issued`, `scored` og `pending` tæller leveringsdøgn med et par modeller.
- `latest.models` viser den oprindelige batteriplan, begge prisgrænser for afladningen og deres varsler. Alle prisgrænser sammenlignes i spotøre/kWh og tidsstempler lagres i UTC.
- `totals` deler resultaterne op efter model, time eller batteriets faste totimersvindue samt oprindelig eller genkalibreret grænse. Et varsel er et gennemsnit på mindst 300 øre/kWh for vinduet eller mindst 300 for den enkelte time. En falsk alarm har en officiel pris under samme grænse. `covered` tæller observationer, hvor prisen var på eller under prisgrænsen.
- Hver model får en månedlig LightGBM-korrektion af P90 ud fra sin oprindelige P90, median, lokaltime og ugedag. Korrektionen kan gå begge veje og har medianen som nedre grænse. Den første træning bruger det arkiverede femårsreplay. Senere træninger tilføjer fuldførte liveobservationer, som allerede var evalueret inden månedens træningsfrist.
- De uforanderlige filer gemmes i `live-chronos/p90-shadow-v1/{issues,scores,calibration}`. Medtag alle tre mapper i backup. Udstedelsen indeholder både de oprindelige model-ID’er, prisgrænser og den oprindelige batteriplan. Evalueringen bruger Energinets kvarterspriser fra moderprognosens officielle arkiv og kontrollerer timegennemsnittene.
- Ved gendannelse på AI-serveren kræves det eksisterende Chronos-miljø, `five-year/curves.json.gz`, `regional-viking-v1/price-de` og de oprindelige livearkiver. Installer de to `scripts/live_p90_*.py` i projektets `scripts`, opret arkivmappen, installer de to systemd-enheder fra denne mappe og aktivér timeren. `journalctl -u ems-p90-shadow.service` viser arbejdsfejl.

