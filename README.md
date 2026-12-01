# EMS Price Predictor & Market Intelligence

EMS samler day-ahead-priser for DK1 og nabozoner, gemmer prisrevisioner i PostgreSQL og arkiverer modellerede timepriser og usikkerhed. Systemet leverer data til et dashboard og et læse-API. Styring af inverter, batteri og ladere ligger uden for denne version.

## Arkitektur

```mermaid
flowchart LR
  S[Pris-, vejr- og nyhedskilder] --> W[Python-worker]
  W <--> P[(PostgreSQL)]
  W <--> M[(Modelartefakter)]
  P --> A[FastAPI]
  A --> D[Webdashboard]
  A --> E[Lokalt EMS]
  W -. valgfri analyse .-> O[OpenAI Responses API]
```

Worker og API bruger samme kodebase. Arbejdsrækkefølgen er import og versionshistorik, prognoser, evaluering, markedsanalyse og visning. APScheduler genoptager arbejdet efter genstart. PostgreSQL advisory locks beskytter jobs og migrationer mod samtidig kørsel. Hver jobkørsel og seneste succes er synlig i **Systemstatus**. Fejl i en ekstern kilde registreres særskilt. Importen genbruger uændrede data og bevarer nye revisioner. HTTP-transporten har tidsgrænser, retry med ventetid og håndtering af kildeoplyst 429-ventetid.

Råpriser gemmes i kildens tidsopløsning. En officiel time kræver en hel original time eller fire gyldige kvarterspriser. Timegennemsnittet vægter kvartererne ens. En delvist offentliggjort time har spor til de kendte kvarterer og markeres som et hul i den officielle dækning. PostgreSQL afviser opdateringer, sletninger og truncate i prognose- og scorearkivet. Den første komplette officielle pris, som scorer et prognosepunkt, gemmes med sine prisrevisioner.

## Kør lokalt

Kopiér `.env.example` til `.env`. Angiv stærke, selvstændige værdier for `POSTGRES_PASSWORD` og `DASHBOARD_PASSWORD`. Start på en maskine med Docker Compose v2.

```sh
docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.local.yml ps
docker compose -f docker-compose.yml -f docker-compose.local.yml logs -f worker
```

Åbn `http://127.0.0.1:8000` og log ind med `DASHBOARD_USER` og `DASHBOARD_PASSWORD`. API-dokumentationen findes på `/docs` og JSON-skemaet på `/openapi.json`. Det lokale override binder porten til loopback. Angiv `EMS_LOCAL_PORT` for at ændre den.

Ved opstart henter workeren som standard 180 dages markedshistorik, udarbejder baselineprognosen, træner LightGBM og sammenligner modellerne, når der er tilstrækkelig historik. Efterfølgende forecaster workeren som standard hvert 30. minut. Den henter primært priser omkring offentliggørelse eller ved huller og laver periodiske genopslag efter revisioner. Der kan gå nogle minutter, før første prognose og modelversion er synlige. Manglende kildehistorik vises som manglende værdier. Den automatiske genoplæring kører søndag kl. 03.20 dansk tid.

## Coolify på Proxmox

Efter en opdatering retter vejrimporten sol og nedbør fra første indsamling. Allerede trænede modeller bruger fortsat deres oprindelige tidsplacering. Nye træninger gemmer tidsplaceringen i modelversionen. Se [Forsøg med leveringstime og kendt DK1-pris](#forsøg-med-leveringstime-og-kendt-dk1-pris) for sammenligningen.

1. Læg projektmappen i et Git-repository, som Coolify kan læse. Vælg din eksisterende Docker-destination i Coolify, opret en **Application** fra repositoryet og vælg **Docker Compose** som build pack.
2. Hvis projektmappen er indlejret, sæt **Base Directory** til `/ems-price-predictor`. Hvis projektets filer ligger i Git-repositoryets rod, sæt den til `/`. Sæt **Docker Compose Location** til `/docker-compose.yml` relativt til Base Directory. Brug hovedfilen alene. [Coolify Docker Compose](https://coolify.io/docs/applications/builds/docker-compose)
3. Tilføj de to påkrævede hemmeligheder i **Environment Variables**. Tilføj eventuelt et separat `EMS_API_TOKEN`. Brug Runtime Variables, og gem værdierne som hemmelige i Coolify. Databasen bruger den interne adresse `db`.
4. Knyt kun en adresse til servicen `api` med containerport `8000`, eksempelvis `https://ems.dit-domæne.dk:8000` i Coolifys servicefelt, hvor sidste port angiver containerens port. Brug din private proxy/VPN eller Coolifys HTTPS-proxy. `db` og `worker` behøver ingen domæner og publicerer ingen værtsporte.
5. Deploy. Tjek, at `db`, `api` og `worker` er healthy. Åbn dashboardets **Systemstatus**. Kontrollér `bootstrap`, `forecast`, `training` og `evaluation`. Healthchecken `/healthz` svarer kun med generisk readiness. Den detaljerede `/api/v1/health` kræver login.
6. Behold Compose-volumenerne `postgres` og `models` ved opdateringer. Brug samme Coolify-resource ved redeploy, så volumenidentiteten bevares. Coolify-konsollen på servicens worker kan køre kommandoerne i næste afsnit uden `docker compose exec worker`.

Aktivér Basic Auth til dashboardet. EMS kan sende `Authorization: Bearer <EMS_API_TOKEN>` til `/api/v1/*`. Brug HTTPS uden for maskinens loopback. Opsæt adgang fra det lokale EMS gennem din private netværksforbindelse, hvis tjenesten skal være lukket for internettet.

### Miljøvariabler

| Variabel | Formål og standard |
| --- | --- |
| `POSTGRES_PASSWORD` | **Påkrævet.** Separat databasehemmelighed. |
| `POSTGRES_USER`, `POSTGRES_DB` | Begge standard `ems`. Vælg før første opstart. |
| `DASHBOARD_PASSWORD`, `DASHBOARD_USER` | **Påkrævet adgangskode** på mindst 12 tegn. Brugernavn standard `ems`. |
| `EMS_API_TOKEN` | Valgfri separat læsetoken, mindst 24 tegn. |
| `OPENAI_API_KEY` | Valgfri. Aktiverer hændelsesfortolkning og daglig rapport. |
| `OPENAI_EVENT_MODEL`, `OPENAI_DAILY_MODEL` | Modeller med Structured Outputs. Begge standard `gpt-4.1-mini`. |
| `NEWS_FEEDS`, `EVENT_BUDGET_DAILY`, `EXTRA_ANALYSIS` | Kommaseparerede RSS/Atom-adresser, standard 12 nye analyserede poster dagligt og højst én ekstra rapport pr. dag. |
| `ENTSOE_TOKEN`, `GIE_API_KEY` | Valgfrie nøgler til henholdsvis ENTSO-E og AGSI+. |
| `LICENSED_MARKET_CSV` | Valgfri filsti inde i worker. Monter filen eller mappen read-only. |
| `WEATHER_ENABLED`, `WEATHER_LATITUDE`, `WEATHER_LONGITUDE`, `WEATHER_MODEL` | Vejr til som standard. DK1-punkt ved 56,2° N og 9,1° Ø, ECMWF IFS. |
| `WEATHER_DE_NORTH_LATITUDE`, `WEATHER_DE_NORTH_LONGITUDE`, `WEATHER_DE_RUHR_LATITUDE`, `WEATHER_DE_RUHR_LONGITUDE` | Repræsentative punkter ved Hamburg (53,6° N og 9,9° Ø) og i Ruhr (51,45° N og 7,01° Ø). |
| `WEATHER_ARCHIVE_DAYS`, `SMARD_ENABLED` | Automatisk vejrarkiv tilbage til 120 dage. Værdien 0 slår automatisk vejrbackfill fra. SMARD er aktiveret som standard. |
| `WEATHER_URL`, `WEATHER_ARCHIVE_URL`, `WEATHER_OBSERVATION_URL`, `WEATHER_API_KEY` | Offentlige Open-Meteo-endpoints som standard. Skift URL og nøgle til dit abonnement eller selvhostede endpoints. |
| `AREAS`, `EDS_URL` | Priszoner som standard DK1, DK2, DE, NO2, SE3, SE4. DK1 hentes altid. |
| `EUR_DKK` | Konfigureret EUR/DKK for modelpriser eller manglende DKK-felt. Standard 7,46038. Officielle DKK-værdier foretrækkes. |
| `BOOTSTRAP_DAYS`, `TRAINING_DAYS`, `MODEL_THREADS` | Standard 180, 730 og 2. Træningsvindue og hentet historik er uafhængige. |
| `RESTLOAD_ENABLED` | Standard true. Arkiverer den medfølgende restlast- og gasmodel parallelt med standardmodellen. |
| `PRICE_POLL_MINUTES`, `AUTO_TRAIN`, `TRAINING_PRICE_PROXY`, `LOG_LEVEL` | Standard 30, true, true, INFO. |
| `DATABASE_URL`, `ARTIFACT_DIR` | Til direkte Python-kørsel med ekstern DB og lokal artefaktmappe. Compose bygger DB-adressen fra Postgres-indstillingerne og gemmer artefakter i `/models`. |

Energinet, de to standardfeeds og NVE kræver ingen nøgler. `ALLOW_UNAUTHENTICATED` kan bruges af Python-tests og er med vilje udeladt i Compose. Behandl Basic- og token-adgang som læseadgang til hele informationssystemet.

### Restlast og gas i drift

Efter deploy registrerer workeren **LightGBM · Restlast og gas** som en selvstændig modelversion til sammenligning. Den medfølgende model estimerer forbrug, vind og sol for DK1 og Tyskland med de tre eksisterende vejrprognosepunkter. Den kombinerer den beregnede restlast med THE D+2-gasprisen i EUR/MWh fra Energinet. Produktions- og forbrugsdata kommer fra Energinet og Fraunhofer Energy-Charts. De tre nye kildejobs kører ved opstart og derefter hver sjette time. Ingen ekstra API-nøgler er påkrævet.

Kontrollér `restload-model`, `restload-the`, `restload-de` og `restload-dk1` under **Systemstatus**. Vælg modellen i **7-døgns prognose** eller **Prognosepræcision**. Når modellen er registreret, arkiveres hvert run med samme udstedelse som de øvrige modeller. Evaluatoren scorer modellens egne prognosepunkter, når officielle priser kommer. Timer uden den nødvendige prisreference, vejr eller en tilstrækkelig aktuel gaspris markeres som manglende. Modellen har endnu ingen kalibrerede usikkerhedsbånd. De historiske forsøg nedenfor brugte antagne offentliggørelsestider for nogle kilder. Den løbende sammenligning bruger data, workeren faktisk havde ved udstedelsen.

## Historik og drift

```sh
# UTC, inklusiv start og eksklusiv slut. Vælg dine datoer.
docker compose exec worker python -m ems.cli backfill 2021-11-22 2026-11-22
docker compose exec worker python -m ems.cli weather-run 2026-07-01T00:00Z
docker compose exec worker python -m ems.cli weather-backfill 2026-07-01 2026-10-01 --step-days 1
docker compose exec worker python -m ems.cli weather-observations 2026-07-01 2026-08-01
docker compose exec worker python -m ems.cli backtest --as-of 2026-11-22T00:00Z
docker compose exec worker python -m ems.cli compare-baselines --as-of 2026-06-01T20:00Z --as-of 2026-11-22T19:37Z
docker compose exec worker python -m ems.cli train
docker compose exec worker python -m ems.cli forecast
docker compose exec worker python -m ems.cli evaluate
```

Prisbackfill henter ét afgrænset bulkudtræk fra hvert relevant Energinet-prisfeed. Prisbackfill kan deles op i datoer, hvis en stor forespørgsel fejler. Vent den angivne tid ved HTTP 429. Under en stor prisbackfill kan live-prishentning springe en kørsel over, mens låsen holdes. Prognoser kan fortsat bruge de senest importerede priser. En ny backfill i samme interval reviderer kun ændrede rækker.

Vejrarkivet hentes automatisk i et separat job efter opstart. Standardvinduet er 120 dage med ECMWF-kørsler fra kl. 00 UTC hver anden dag. En kørsel springes over, når alle fem vejrvariable har timeværdier for alle tre steder i de første 168 timer fra den antagne tilgængelighed (kørselsstart + 8 timer). Delvise svar bevarer de brugbare observationer i prognosearkivet. Jobbet angiver manglende timer pr. sted og variabel og prøver igen ved næste backfill af perioden. Brug `weather-backfill` til længere vinduer eller daglig opløsning. Arkiverede vejrobservationer er reanalyse og gemmes separat til kontrol og analyse. De indgår aldrig i fremtidige vejrfeatures. Modelartefakter er LightGBM-tekst og JSON, uden Python-pickle. ML kan trænes på en separat maskine med adgang til en databasekopi. Flyt DB-backup og modelvolumen samlet, så valgte modelversioner og artefakter følges ad. `AUTO_TRAIN=false` deaktiverer automatisk træning på en inference-maskine. Intel i3/4 GB er et designmål og skal måles på destinationsmaskinen.

### Model, usikkerhed og tidskorrekthed

- **Baseline** tager medianen af samme lokale time og ugedag fra op til fire tidligere uger. Ved huller bruger den samme lokale time fra op til 30 tidligere døgn. Uden lignende priser bliver prognosen `missing`.
- **Baseline med nyere prisprofil** kombinerer samme baseline med prisniveauet fra de tre seneste komplette, tilgængelige DK1-døgn og en ugedagsopdelt timeprofil fra op til 28 døgn. Workeren kalibrerer og arkiverer den parallelt som `baseline-recent` efter næste træning. Den kan vælges i dashboardets modelsammenligning eller med `/api/v1/forecast?model=baseline-recent`. Modelvalget for standardprognosen bruger fortsat den eksisterende modelkonkurrence, mens den nye model opbygger sammenlignelige live-resultater.
- **LightGBM** bruger kalender, horisont, historiske DK1- og nabopriser og tilgængelige vejr-, produktions-, load- og markedsvariable. Manglende værdier bliver NaN, og modelrapporten viser inputdækningen for fit, kalibrering og test. Baseline og seneste LightGBM arkiveres separat. En udfordrer sammenlignes med baseline og den aktive model på samme holdout, hvis den aktive models fit-vindue ligger før holdout. Modellen med lavest MAE kan vælges. Prognosearkivet gemmer også version og inputrevisioner pr. punkt.
- **LightGBM · Vejr og Tyskland** er den parallelle model `lightgbm-de-weather`. Den justerer DK1-baseline med et lært residual fra tyske laggede priser, DK1-produktion, vejrudsigt for Jylland, Nordtyskland og Ruhr samt tyske efterspørgselssignaler. I denne model er DE det eneste udenlandske spotprisområde blandt inputtene. Kalenderen skelner mellem weekender, landsdækkende tyske helligdage, regionale helligdage i Nordtyskland og Nordrhein-Westfalen, mulige brodage, jul/nytår og danske helligdage. Brodage og helligdage er kalenderinput for efterspørgsel. De dokumenterer ikke planlagte lukninger på enkelte fabrikker. [Energinets markedsrapport](https://en.energinet.dk/media/v2fhaaxv/250226-electricity-market-report-2025.pdf) · [Nordrhein-Westfalens helligdagslov](https://recht.nrw.de/lrgv/gesetz/01012000-bekanntmachung-der-neufassung-des-gesetzes-ueber-die-sonn-und-feiertage/) · [Dansk helligdagslov om store bededag](https://www.retsinformation.dk/eli/lta/2023/214)
- **Vejrtest for den tyskfokuserede model.** To LightGBM-varianter trænes på samme priser, kalender og holdout. Vejrfelterne maskeres i kontrolmodellen. MAE sammenlignes kun på fælles timer med temperatur, vind og solstråling i alle tre områder. Træning kan bruge op til 450 dages priser til kalendereffekter og kræver vejr på mindst 14 startdage i fit og 7 i hver af kalibrering og holdout. Når vejr mangler i en live-time, bruger modellen baseline med et eksplicit flag. Standardprognosen bruger fortsat den eksisterende modelkonkurrence, mens den tyskfokuserede model opbygger live-resultater.
- **LightGBM · DE-LU → DK1** er den parallelle model `lightgbm-de-coupled`, inspireret af EpexPredictors totrinsidé. Første trin forudsiger DE-LU med egne prissignaler, vejret i Nordtyskland og Ruhr, tysk kalender og tilgængelige tyske efterspørgselssignaler. Andet trin får den tyske prognose som ekstra input. En komplet tysk pris kan kun bruges som officiel, hvis systemet havde registreret den ved udstedelse. I backtest genberegnes første trin inden hver blok på 28 dage. De tyske træningslabels skal være både leveret og tilgængelige ved blokkens start. På fælles DK1-timer måler vi prisfejl og den realiserede merpris for det valgte billigste to-timers vindue relativt til det billigste vindue med kendt facit. Ved manglende tysk input falder modellen tilbage til vejrmodellen, og hvert prognosepunkt arkiverer det tyske input og kildestatus, når det er anvendt. [EpexPredictor](https://github.com/b3nn0/EpexPredictor#how-it-works)
- **Varme- og kølebehov** har separate timefeatures for Jylland, Nordtyskland og Ruhr. Fra den tidskorrekte udetemperatur beregnes varmegradtimer som `max(0, 18 °C − temperatur)` og kølegradtimer som `max(0, temperatur − 22 °C)` for et timeinterval. Grænserne er valgt til projektets forsøgsmodel. De måler temperaturbelastning og kan ikke omsættes direkte til kWh eller en bestemt prisændring. Modellen modtager også den rå temperatur, vind og solstråling. En tredje model trænes med samme data og rå temperatur uden gradtimer, så holdout-rapporten kan vise gradtimernes ekstra bidrag og tælle testtimer med varme- og kølesignal. [Eurostat om varme- og kølegraddage](https://ec.europa.eu/eurostat/cache/metadata/EN/nrg_chdd_esms.htm)
- **Backtest** bruger tre kronologiske blokke med 10-dages mellemrum og én simuleret starttid pr. dag kl. 14 dansk tid. Tilgængelighedskravet gælder features og labels ved hver skæringsdato. Energinets prisfeed har ingen individuel publiceringstid. Ved første historiske import kan en pris derfor med `TRAINING_PRICE_PROXY=true` bruges i en simulation fra leveringsslut plus 48 timer. Kundens senere registrerede revisioner får første observerede tidspunkt. Den konservative forsinkelse kan ikke rekonstruere uobserverede revisioner eller historisk day-ahead-dækning. Backtest mærkes `historical_price_proxy` og adskilles fra live-prognosefejl. Sæt variablen til false for udelukkende at bruge først observerede priser. Det giver begrænset evaluerbar træningshistorik ved opstart.
- **Vejr** bruger live-vintages fra første registrering. Single Runs gemmer modelkørslens initialisering og bruger en eksplicit 8-timers tilgængelighedsforsinkelse for rekonstruktion. Det er en antagelse for ECMWF IFS og kræver ny validering, hvis man skifter model. De publicerede tidsstempler for udgivelser og revisionsdata afhænger af kilden. Åbne observationer med ukendt udgivelse kan først bruges fra det tidspunkt, workeren hentede dem.
- **P10/P50/P90** bruger empiriske residualkvantiler baseret på den separate kalibreringsblok. Hver 24-timers lead-gruppe kræver mindst 100 residualer, mindst 100 holdout-punkter og en målt P10–P90-dækning på 70–90 % omkring målet på 80 %. Horisonter uden tilstrækkelig dækning får `null`-percentiler og en forklaring i `quality.interval`. Auditmålingerne bliver i modelrapporten. Faktisk dækning og pinball loss måles også efter offentliggørelse i drift. Døgnsammenligning kræver frigivne intervaller for de forudsagte timer og mindst 14 hele residualforløb fra kalibreringsblokken.
- **Prisniveauer** bruger grænser ved P25, P75 og P90. Ugen bruger de første 168 timers kurve. Sæsonniveauet bruger tilgængelige priser for den relevante kalendermåned fra op til tre år tilbage. Billigste og dyreste døgn rankes blandt komplette lokale døgn med 23, 24 eller 25 timer. De viste opladnings- og salgsvinduer er tre ikke-overlappende perioder á to timer rangordnet efter gennemsnitlig spotpris.
- **Evaluering** arkiverer første match mellem en udstedt ikke-officiel prognose og en senere komplet officiel pris. Brugerfladen viser MAE, RMSE, fejl på mindst 100 EUR/MWh, dækning, døgnrangering og billigste/dyreste døgn. Lead-sammenligninger bruger nærmeste faktiske prognose inden for ±3 timer af henholdsvis 1, 2, 3, 5 og 7 døgn. Døgnrankingen i accuracy måler fuldt forudsagte lokale døgn, mens den aktuelle prognose også kan rangere komplette officielle døgn.
- **Nyhedssignaler** opbevarer feedartikel, versionsdato og fortolkning hver for sig. Live- og træningsfeatures kræver, at original publicering, hentning og fortolkning alle er på eller før prognosens tidspunkt. Den parrede sammenligning træner samme LightGBM-opsætning med og uden signal og sammenligner MAE på samme holdout med aktive nyheder. Den kræver mindst 14 fit-datoer og 7 evalueringsdatoer med retningssignal. `no_improvement` og `insufficient_data` vises eksplicit. Da fortolkninger ikke backdates, kan sammenligningen først udfyldes efter drift over tid.

## Kilder og begrænsninger

| Kilde | Opløsning og frekvens | Adgang, historik og brug |
| --- | --- | --- |
| [Energinet DayAheadPrices](https://www.energidataservice.dk/tso-electricity/DayAheadPrices) | 15 min. Næste lokale døgn dagligt. | Gratis, ingen nøgle, fra 1. oktober 2025. DK1/DK2/DE/NO2/SE3/SE4. DKK/MWh og EUR/MWh. |
| [Energinet Elspotprices](https://www.energidataservice.dk/tso-electricity/Elspotprices) | 1 time. Historisk feed. | Gratis, ingen nøgle, gennem 30. september 2025. Femårsbackfill mulig på tværs af prisfeeds, hvor zonerne har dækning. |
| [Energinet Forecasts_Hour](https://www.energidataservice.dk/tso-electricity/Forecasts_Hour) | 1 time, løbende opdateringer. | Gratis. Vind og sol i DK1/DK2. Workeren gemmer den aktuelle udgave af prognosen. Tidligere revisioner kræver eget arkiv. |
| [Energinet ProductionConsumptionSettlement](https://www.energidataservice.dk/tso-electricity/ProductionConsumptionSettlement) | 1 time, med afregningsforsinkelse. | Gratis. Produktion pr. teknologi, samlet elforbrug og observeret udveksling. Workeren genhenter seneste 45 dage. |
| [Open-Meteo Forecast](https://open-meteo.com/en/docs), [Single Runs](https://open-meteo.com/en/docs/single-runs-api), [Archive](https://open-meteo.com/en/docs/historical-weather-api) | Timer. Live hentes ved opstart og hver tredje time. | Vind i 100 m, temperatur, stråling og nedbør i DK1, Nordtyskland og Ruhr. ECMWF IFS Single Runs fra 2024 ifølge kilde, med varierende dækning. Historiske observationer er reanalyse. Gratis endpoint til ikke-kommerciel brug. [Priser og vilkår](https://open-meteo.com/en/pricing) |
| [SMARD Netzlast](https://www.smard.de/page/en/wiki-article/5884/6036/electricity-consumption) | 15 min. Faktisk og forventet national tysk netlast hentes hver tredje time. | Gratis. Bruger de offentlige datafiler bag Bundesnetzagenturs diagrammer. Netlast inkluderer alle sektorer. Målepunktet konverterer MWh pr. kvarter til gennemsnitlig MW. Den hentede udgave kan først bruges fra første registrering. |
| [Eurostat sts_inpr_m](https://ec.europa.eu/eurostat/databrowser/view/sts_inpr_m/default/table?lang=en) | Månedligt industriindeks. Poll dagligt. | Gratis. Tysk produktion i industri ekskl. byggeri, sæson- og kalenderkorrigeret, 2021=100. Offentliggjorte tal kan blive revideret. De kommer først ind i modellen ved første registrering og angiver hverken timeforbrug eller planlagte lukninger. |
| [ENTSO-E Transparency Platform](https://www.entsoe.eu/data/transparency-platform/) | Kildens opløsning. Hentes dagligt, når nøglen er sat. | Valgfri A65 for faktisk og forventet DK1-load. Kræver egen konto og token. Kildens udgivelsesmetadata arkiveres, hvor de er tilgængelige. Har ingen aktiveret transmissionskapacitetsadapter i v1. |
| [NVE Magasinstatistikk](https://api.nve.no/doc/magasinstatistikk/) | Uge. Hentes dagligt. | Offentligt norsk magasinfeed. Workeren gemmer seneste fem uger pr. norsk prisområde. Model bruger NO2. |
| [GIE AGSI+](https://agsi.gie.eu/) | Gasdøgn. Hentes dagligt. | Valgfri europæisk gaslagerfyldning. Egen API-nøgle og GIE-vilkår. |
| [EEX Market Data Hub](https://www.eex.com/en/market-data/market-data-hub) | Afhænger af aftale og produkt. | Egen licenseret CSV-adapter for TTF front-month og EUA. Ingen standardimport fra et betalt marked. |
| [Kommissionens pressefeed](https://ec.europa.eu/commission/presscorner/api/rss?language=en), [EIA pressefeed](https://www.eia.gov/rss/press_rss.xml) | Ved publicering, poll hver time. | Gratis. Titel, publiceringstid og afgrænset kildeuddrag. Tilføj flere juridisk tilgængelige feeds i `NEWS_FEEDS`. Feedene dækker ikke alle danske kraftværksudfald og netbegrænsninger. |

Energi Data Service-data krediteres **Energinet (www.energidataservice.dk)** under CC BY 4.0. Backfill og kildestatus afhænger af upstream dækning og rate limits. [Energinet API-guide](https://www.energidataservice.dk/guides/api-guides) · [Energinet vilkår](https://www.energidataservice.dk/terms-and-conditions)

Den licenserede CSV skal have kolonnerne `name,source,start,end,published_at,value,version`. Tidsstempler skal have UTC-offset. De genkendte indikatorer er `ttf_front_eur_mwh` og `eua_eur_t`. Brug de originale publiceringstider og adskilte versioner for leverandørens rettelser. Gem og del kun data inden for licensvilkår.

OpenAI-komponenten bruger Responses API med Structured Outputs. Kildelink, versionsdato og event-ID følger hvert resultat. Feltet `source_claim` gengiver en påstand fra kilden, og `interpretation` er modellens vurdering. Tekst fra feeds behandles som data i prompten. En daglig rapport ventes efter kl. 13.15, når næste døgn har komplet officiel dækning. Efter kl. 18 kan rapporten laves med markering af manglende officielle data. En væsentlig ny hændelse med valideret kildeuddrag kan udløse én ekstra rapport. Artikler, rapporter, prompts og modelversioner har særskilte arkivfelter. Ekstern OpenAI-websøgning er fravalgt i v1. [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)

## REST API

Alle intervalgrænser er `[start, end)` i UTC. Danske kalendervalg, rangering og visning bruger Europe/Copenhagen. Pris- og fejlmålinger bruger EUR/MWh, med ekstra DKK/kWh for spotpriser og prognoser. Alle spotpriser er ekskl. moms, tariffer og afgifter. En manglende værdi er `null`. Ingen API-kald kontakter eksterne kilder direkte.

| GET | Parametre og respons |
| --- | --- |
| `/api/v1/prices/actual` | `area`, `start`, `end`, `as_of`. Returnerer `rows` med native prisintervaller, datakilde og revision. Maks. 32 dage pr. forespørgsel. |
| `/api/v1/forecast` | `area=DK1`, `hours=168`, `model` eller `forecast_id`. Returnerer `points`, `inputs` og `summary`. Uden filter vælges seneste aktive prognose. |
| `/api/v1/forecast/history` | `model`, `target`, `limit`. Med `target` returneres tidligere priser for leveringstimen og `lead_comparisons` pr. modelversion. |
| `/api/v1/forecast/comparison` | `date` i dansk lokal tid, `mode=delivery` eller `mode=issue` og valgfri `model`. Officielle timepriser og arkiverede prognosekurver på samme tidsakse. |
| `/api/v1/forecast/accuracy` | `days`, `model`, `lead_day`. Målinger i `by_version`, `by_lead_band`, `timeline` og `daily`. |
| `/api/v1/forecast/battery` | `days=7` (1–30). Valgfrit `lead_day` (1, 2, 3, 5 eller 7). Fælles DK1-kørsler med ladevinduer, afladevinduer, døgnets MAE og rangering på målt spotværdi. Ved fast horisont vælges den nærmeste kørsel til leveringsdøgnets danske midnat minus 24 × `lead_day` timer (±3 timer, tidligste ved lighed). Når vinduet er lukket, vises manglende kørsler og modelplaner. Dækning tæller leveringsdøgn til og med i dag siden batteriarkivets start inden for den valgte periode. |
| `/api/v1/market/intelligence` | `limit`. `enabled` og arkiverede rapporter i `rows`. |
| `/api/v1/market/events` | `limit`. Fortolkninger med kilderevision i `rows`. Feedposter i `news`. |
| `/api/v1/market/indicators` | Seneste tilgængelige observation pr. indikator/område i `rows`. |
| `/api/v1/models` | `limit`. `champion` og modelversioner med parametre og backtest i `rows`. |
| `/api/v1/health` | DB, worker-heartbeat, jobstatus og seneste prognose. |

`hours` tæller timer efter `anchor`. API'et inkluderer også timerne fra oprettelsestimen frem til `anchor` med status `official`, `predicted` eller `missing`. `inputs.official_until` er slutningen af den seneste kendte native pris. `anchor` runder slutningen op til en hel time. En komplet officiel time identificeres med `official_at_issue=true`. For de enkelte kvarterer kan EMS kalde `prices/actual` med prognosens `created_at` som `as_of`. `horizon` er `short` under 48 timer, `medium` fra 48 til under 96 timer og `long` fra 96 til 168 timer efter anker. `lead_hours` måler afstanden fra udstedelse til leveringstimens start. Standardoversigten og `summary` dækker de første 168 timer fra oprettelsestimen, mens det fulde `points`-array kan strække sig længere. `p10`, `p50` og `p90` står i EUR/MWh; `p10_dkk_kwh` osv. i DKK/kWh. Officielle rækker har native revisions-ID'er i `input_ids.prices`. Delvise officielle timer har ID'er i `input_ids.partial_official_prices`.

På **Præcision** viser **Officielle priser og tidligere prognoser** de offentliggjorte priser sammen med arkivet. Vælg **Leveringsdato** for én kurve fra hver af de syv foregående lokale kalenderdage. Vælg **Udstedelsesdato** for den seneste kørsel den dag og se kurven frem til og med syv kalenderdage efter. Tabellen viser dagsgennemsnit for komplette døgn samt den arkiverede og officielle pris for den valgte time. Skift mellem sommer- og vintertid følger de faktiske 23, 24 eller 25 timer i leveringsdøgnet. Allerede kendte priser beholder statussen fra udstedelsen, og manglende kørsler vises som huller. API'et returnerer tidsintervaller i UTC. Hver series `values` følger rækkefølgen i `intervals`, med `null` hvor arkivet eller den officielle timepris mangler.

**Batterisammenligning · DK1** arkiverer én simuleret plan pr. prognose og fuldt forudsagt lokalt leveringsdøgn. Planen vælger to timers opladning fulgt af to timers afladning, hvis det giver et positivt forventet spotspænd. Døgnets dyreste forventede to timer registreres også. Rangeringen bruger den sidste fælles prognosekørsel for hver dag og sammenligner døgn med komplette, ens faktiske timepriser for alle seks modeller. `missed_spread` er forskellen til samme cykel valgt med facit, og `peak_miss` måler prisforskellen til døgnets faktiske pristop over to timer. Spotværdien regnes før tariffer, afgifter og batteritab. Arkivet starter ved første kørsel efter deployment.

```sh
curl -H "Authorization: Bearer $EMS_API_TOKEN" \
  'https://ems.dit-domæne.dk/api/v1/forecast?area=DK1&hours=168'
```

## Backup og restore

Tag backup af **både** database og modelvolumen. Kør fra samme Compose-projekt på Linux. Hold worker midlertidigt stoppet til dato og artefakter er kopieret. Opbevar backups med begrænset adgang og test restore på en separat destination.

```sh
docker compose stop worker
docker compose exec -T db sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc' > ems-db.dump
docker compose run --rm --no-deps -T worker tar -C /models -czf - . > ems-models.tar.gz
docker compose start worker
```

Restore til en ny, tom DB og et tomt modelvolumen med de valgte Compose-hemmeligheder. Start kun DB til restore, så API/worker først migrerer, når backupen er på plads.

```sh
docker compose up -d db
docker compose exec -T db sh -c 'pg_restore --exit-on-error --no-owner -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < ems-db.dump
docker compose run --rm --no-deps -T worker tar -C /models -xzf - < ems-models.tar.gz
docker compose up -d --build
```

Verificér `/api/v1/health`, seneste forecast-ID og at de valgte modeller kan generere en ny prognose. Arkivet vokser med antal modeller og prognosefrekvens. Dimensionér disk og backup efter faktisk vækst og bevar de bestående rækker.

## Tests

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
python tests/live_smoke.py --require-lightgbm
```

Enheds- og API-tests bruger kontrollerede testdata i en isoleret SQLite-database. Stakken bruger PostgreSQL i drift. `tests/live_smoke.py` bruger en allerede startet Compose-stack med ægte Energinet-data og kontrollerer native kvarterspriser, officielle timeværdier, 168 forudsagte timer, LightGBM og intervalfrigivelsen.

`tests/browser_smoke.py` bruger Playwright og en installeret Chrome til at afprøve alle fem dashboardsider ved 390 og 1440 px. Installér eventuelt Playwright i testmiljøet og kør `python tests/browser_smoke.py` efter opstart.

Den lokale Docker-test den 22. november 2026 importerede 443.124 originale prisrækker i perioden `2021-11-22T00:00Z` til `2026-11-22T00:00Z`, fordelt på seks priszoner. De 202.884 rækker fra Elspotprices er timepriser. De 240.240 rækker fra DayAheadPrices er kvarterspriser. Begge prisfeeds, Energinets produktionsprognoser og afregningsdata, Open-Meteos live- og arkivdata, NVEs magasindata og de to standardfeeds blev afprøvet med rigtige svar.

I testen med et træningsvindue på 730 dage havde baseline en MAE på 97,93 EUR/MWh, og LightGBM havde 140,09 EUR/MWh på 4.536 timeprognoser fra 21 simulerede startdage. Backtesten brugte `historical_price_proxy`. P10–P90-dækningen var henholdsvis 52,2 % og 32,7 %. Baseline blev valgt, og ingen af horisontgrupperne bestod intervaltesten i denne kørsel.

Benchmarkkommandoen sammenligner samme timeprognoser på tværs af valgte 21-dages perioder og måler både prisfejl og rangering af komplette døgn. På 12 yderligere prisperioder med 252 startdage og 54.432 timeprognoser gik MAE fra 59,89 til 56,99 EUR/MWh med den nyere prisprofil. Modellen med nyere profil gav lavere MAE i 7 af 12 perioder. Rangeringen varierede mellem perioderne, så modellen er tilgængelig som parallel prognose. Resultatet bruger historiske DK1-priser og den samme tilgængelighedsantagelse som den øvrige backtest.

Vejr- og Tysklandstesten hentede 63 ECMWF-kørsler for hvert af de tre punkter, aktuelle SMARD-serier og 12 månedstal fra Eurostat. På de 4.384 testtimer med vejrdækning i alle tre områder var MAE 132,42 EUR/MWh for modelvarianten uden vejr, 101,82 med vejr og 98,57 for baseline. Tyske load- og industrivintages kunne endnu ikke bruges i den historiske holdout, fordi de først blev registreret ved installationen. En lokal prognose blev arkiveret med vejr registreret i alle 168 forudsagte timer. Baseline forblev standard.

Temperaturtesten sammenlignede samme vejrmodel med rå temperatur alene som temperatursignal og med rå temperatur plus gradtimer. På de 4.384 efterårstimer faldt MAE fra 101,82 til 101,13 EUR/MWh. Alle timer havde et varmesignal i mindst ét område, og ingen havde et kølesignal. Rapporten kan tælle en time i begge kategorier, når forskellige områder har forskellige behov. Prognosearkivet gemmer de anvendte temperaturgrænser sammen med modelversionen.

På en separat sommerholdout med 4.393 timer og 1.576 timer med kølesignal i mindst ét område gik MAE fra 31,05 til 31,17 EUR/MWh med gradtimer. Effekten varierede altså mellem de to testperioder. Temperaturen indgår i den parallelle vejrmodel, og standardprognosen bruger fortsat baseline.

Totrinsforsøget sammenlignede samme DK1-model med og uden DE-LU-prisprognosen på de samme trænings- og testtimer. På 4.393 sommertimer gik MAE fra 31,22 til 31,38 EUR/MWh. På 4.384 efterårstimer gik den fra 105,71 til 106,38 EUR/MWh. Den gennemsnitlige realiserede merpris for det valgte billigste to-timers vindue gik fra 16,76 til 15,46 EUR/MWh om sommeren og fra 55,70 til 56,35 EUR/MWh om efteråret. Hver periode havde 21 prognosestartdage til vinduessammenligningen. Alle tyske input på testtimerne var prisprognoser fra første trin. Baseline forblev standard, og den lokale test arkiverede 168 forudsagte DK1-timer med en særskilt DE-LU-prognose for hver time.

### Historisk test af forbrug

Den separate benchmark sammenligner sæsonbaseline og fire LightGBM-varianter på de samme DK1-pristimer. LightGBM bruger pris, kalender og arkiveret vejr, hvor det findes. De tre udfordrere får desuden en forbrugsprofil beregnet fra tidligere observationer i DK1, Tyskland eller begge områder. Profilen bruger samme lokale time og ugedag, seneste tilgængelige uges niveau og ændringen fra ugen før.

De fire kronologiske testperioder har 21 daglige udstedelser hver. Hver udstedelse scorer 168 timer efter midnat ved afslutningen af næste leveringsdøgn. Det er en historisk antagelse om grænsen for normalt offentliggjorte priser. Modellen trænes før hver periode. Kun leveret og tilgængeligt prisfacit kan bruges i træningen. Der bruges en estimeret forsinkelse på 21 dage fra leveringsslut for Energinets afregnede DK1-forbrug og to dage for SMARDs tyske netlast. Observationerne er de versioner, som kilderne leverede ved backfill. Rapporten mærkes `historical_availability_proxy`, fordi de oprindelige forbrugsversioner ikke er verificeret. Den tester værdien af forsinkede observationer og deres afledte profiler. Officielle forbrugsprognoser skal evalueres separat med deres versioner ved hver prognoseudstedelse.

Kør fra projektmappen med projektets Python-afhængigheder og adgang til en database med Energinets prisarkiv og Open-Meteos historiske prognosekørsler.

```bash
python -m scripts.compare_load_signals data/load-history-study.json --download
python -m scripts.compare_load_signals data/load-history-study.json --output data/load-signal-backtest.json
```

Benchmarken læser databasen og skriver dataudtræk og rapport til de angivne filer. [Energinets afregningsdata](https://www.energidataservice.dk/tso-electricity/ProductionConsumptionSettlement) · [Bundesnetzagentur SMARD](https://www.smard.de/en/downloadcenter/download-market-data/)

Kørslen den 22. november 2026 brugte 17.761 timers DK1-forbrug og 18.045 timers tysk netlast siden november 2024. På 14.112 timeprognoser fra 84 udstedelser lå LightGBM-kontrollen på 39,38 EUR/MWh i MAE. Med DK1-forbrug endte den på 40,01, med tysk forbrug på 41,55 og med begge på 41,30 EUR/MWh. På 9.152 testtimer med arkiveret vejr i alle tre områder gav DK1-forbruget praktisk talt samme MAE som kontrollen, henholdsvis 49,19 og 49,19 EUR/MWh. Den faktiske merpris for det valgte to-timers opladningsvindue steg fra 23,96 til 30,26, 27,69 og 28,04 EUR/MWh for de tre udfordrere. Resultaterne giver ikke grundlag for at aktivere de afprøvede forbrugsprofiler i standardmodellen.

### NO2-vandkraft og Skagerrak

`python -m scripts.compare_no2_hydro_export` matcher lokale uger i Energinets timeudveksling `ExchangeNO_MWh` for DK1 med NVE’s ugentlige magasinstand for NO2. Ugen med udveksling starter den første mandag efter normal onsdagspublicering af magasinstanden. Magasinstandens afvigelse måles mod medianen for samme ISO-uge i 2001–2020. Analysen kræver komplette udvekslingsuger, inklusive korrekte timeantal ved sommertid. `--download-hydro` henter timeproduktion for NO2 fra Elhub. Kildedata og rapporter ligger lokalt under `data/`.

I 305 komplette uger fra januar 2021 til november 2026 var den norske eksport til DK1 i gennemsnit 108,6 GWh/uge i fjerdedelen med lavest sæsonjusteret magasinstand og 162,2 GWh/uge i den højeste fjerdedel. Ved fradrag af returflowet var værdierne 56,6 og 136,6 GWh/uge. Korrelationen mellem magasinstandens sæsonafvigelse og nettoeksport faldt fra 0,29 til 0,21, da vi tog højde for måned og år. Målt vandkraftproduktion i samme uge havde en justeret korrelation på 0,67 med nettoeksporten. Forrige uges tilstrømning, estimeret som målt vandkraftproduktion plus ændringen i lagret vandenergi, havde en justeret korrelation på 0,06. Vandregnskabet bruger historiske observationer i de versioner, som kilderne leverede ved udtrækket. Denne analyse måler historiske sammenhænge i udveksling. En efterfølgende prognosetest kræver data tilgængelige ved udstedelse.

[NVE’s magasin-API](https://api.nve.no/doc/magasinstatistikk/) · [Energinets udvekslingsdata](https://www.energidataservice.dk/tso-electricity/ProductionConsumptionSettlement) · [Elhubs produktionsdata](https://api.elhub.no/energy-data-api/price-areas)

### Pristest med NO2-magasiner og Skagerrak

Pristesten bruger samme fire testperioder, pris- og vejrsignaler som forbrugsstudiet. Varianterne får magasinstandens sæsonafvigelse og ugeændring, Skagerrak-kapacitet eller begge signaler. NVE-observationen bliver tidligst tilgængelig den følgende torsdag kl. 00 dansk tid. Hvis der er registreret en senere planlagt publicering, bruges den senere grænse. NVE’s historiske rettelser er ikke rekonstrueret.

JAO’s `MaxBflow` viser beregnet maksimal fysisk strøm i hver retning under netbegrænsningerne. Modellen får minimum og middel for begge retninger i det seneste kendte day-ahead-døgn. En dag med manglende eller senere opdaterede intervaller behandles som manglende. JAO’s `lastModifiedOn` fortolkes som UTC, hvilket giver en senere tilgængelighedsgrænse end ved fortolkning som dansk eller norsk lokal tid. Kapaciteten i de syv efterfølgende prognosedøgn indgår ikke som fremtidig information. Testen evaluerer værdien af den senest offentliggjorte kapacitet. Den evaluerer ikke planlagte udfald flere dage frem.

```bash
python -m scripts.compare_no2_price_signals --download-capacity
python -m scripts.compare_no2_price_signals
```

Gem NVE’s historiske NO2-udtræk som `data/no2-reservoirs-source.json`. Sammenligningen læser pris- og vejrarkivet og skriver `data/no2-skagerrak-price-backtest.json`. [Nordic RCC om publiceringstidspunkt](https://nordic-rcc.net/high-level-overview-of-the-nordic-flow-based-process/) · [JAO’s datahåndbog](https://publicationtool.jao.eu/PublicationHandbook/Nordic_PublicationTool_Handbook_v1.8.1.pdf)

Den lokale kørsel sammenlignede 14.112 timeprognoser fra 84 udstedelser. Magasinstanden var tilgængelig ved alle udstedelser, og de komplette JAO-data var tilgængelige ved 80. LightGBM-kontrollen havde en MAE på 39,38 EUR/MWh. Med magasinstand var den 40,88, med Skagerrak-kapacitet 40,56 og med begge signaler 40,86 EUR/MWh. Den gennemsnitlige realiserede merpris for det valgte to-timers vindue var henholdsvis 23,96, 27,10, 30,30 og 26,25 EUR/MWh. Den parallelle test gav samlet højere prisfejl og dyrere valgte opladningsvinduer for alle tre varianter.

### CPU-backtest af forventet restlast

Restlast beregnes som forventet forbrug minus forventet vind- og solproduktion. Første trin træner særskilte LightGBM-modeller for hver af de tre størrelser i DK1 og Tyskland. Modellerne bruger kalender, gamle tilgængelige målinger og arkiverede ECMWF-prognoser fra Jylland, Nordtyskland og Ruhr. Første trin genberegnes i blokke på 28 dage. For hvert træningseksempel skal målet være leveret før blokstart og have passeret den antagne dataforsinkelse på 21 dage i DK1 eller to dage i Tyskland. Senere revisioner af målingerne er ikke rekonstrueret. Vejrdata bruger projektets regel om tidligst otte timer efter modelkørslens start. Restlast bevares som negativ, hvis vind og sol forventes at overstige forbruget.

Andet trin sammenligner identiske prognosedatoer for en LightGBM-kontrol og varianter med beregnet restlast i DK1, Tyskland, begge områder og begge områder sammen med den senest kendte JAO-kapacitet for næste leveringsdøgn. På 14.112 timeprognoser fra 84 udstedelser i juli–oktober 2026 sænkede begge restlaster den samlede MAE fra 48,66 til 48,12 EUR/MWh. Samtidig steg merprisen i det valgte to-timers vindue fra 18,22 til 19,23 øre/kWh. Sæsonbaselinen havde den laveste merpris for opladning på 14,69 øre/kWh. Restlastprognoserne dækkede 97,4 % af testtimerne. De reducerede fejl for selve restlasten fra 1.167 til 1.039 MW i DK1 og fra 9.929 til 7.307 MW i Tyskland sammenlignet med en profil fra tidligere uger.

Den beskrivende regressionsanalyse fjerner det gennemsnitlige prisniveau for hver udstedelse og deler den forventede restlast ved den 75. percentil før første testperiode. Gruppen med mindst én importgrænse på højst 1.000 MW i det senest kendte kapacitetsdøgn omfattede 16 testudstedelser. Analysen viser sammenhænge i stikprøven. Den bruger en forenklet kapacitetsindikator og kan ikke identificere virkningen af et kabeludfald. Gaspriser indgår ikke i denne ablation.

```bash
python -m scripts.compare_residual_load --download
python -m scripts.compare_residual_load
```

Benchmarken læser pris- og vejrarkivet og det eksisterende JAO-udtræk `data/skagerrak-jao-source.json`. Resultaterne skrives til `data/residual-load-price-backtest.json`. [Energinets DK1-målinger](https://www.energidataservice.dk/tso-electricity/ProductionConsumptionSettlement) · [Fraunhofer ISE’s tyske målinger](https://api.energy-charts.info/) · [Open-Meteos arkiv for individuelle modelkørsler](https://open-meteo.com/en/docs/single-runs-api)

`python -m scripts.compare_residual_load --components-only` skriver `data/residual-load-forecast-diagnostics.json` med MAE for de enkelte komponenter pr. prognosedøgn, realiseret forbrug og restlast, gennemsnitlig afvigelse og træfsikkerhed over grænsen for høj restlast. Grænsen er den 75. percentil af de tidskorrekte estimater fra før den første testperiode, angivet separat for hvert område.

Diagnosen gav 0,91 GW i MAE for det første ukendte DK1-døgn og 1,12 GW for det syvende. For Tyskland var fejlene 5,82 og 8,25 GW. Vindprognosen havde den største MAE blandt de tre komponenter i begge områder. Over den tyske grænse på 33,26 GW fangede modellen 66,1 % af de faktisk høje timer. Blandt timer markeret som høje af modellen lå 74,4 % faktisk over grænsen.

### Gaspris i restlaststudiet

Energinets åbne `GasDailyBalancingPrice` indeholder den tyske THE-pris pr. gasdag fra oktober 2022. Gem API-svarets `records` som `data/gas-daily-energinet-source.json`. Benchmarken omregner `THEPriceDKK_kWh` til EUR/MWh med kildens kurs i DKK pr. 100 EUR. Den bruger senest tilgængelige pris og forskellen fra en uge tidligere. Feltet dækker det tyske gasmarked. TTF-terminspriser kan fortsat leveres via den valgfrie CSV-adapter.

Studiet sætter en historisk tilgængelighedsgrænse kl. 00 dansk tid to kalenderdage efter gasdagens dato. Det oprindelige publiceringstidspunkt og de uvaliderede versioner er ikke tilgængelige i udtrækket. Resultatet er markeret med `historical_availability_proxy`. Prisen ved prognoseudstedelsen er den samme for de følgende 168 timer. De matchede forsøg sammenligner LightGBM med gas alene, prognosticeret restlast fra begge områder alene og begge typer input sammen. Den supplerende analyse af høj tysk restlast anvender tærsklen beregnet før første holdout.

```bash
python -m scripts.compare_residual_load --gas-price-study
```

Rapporten gemmes som `data/gas-price-backtest.json`. [Energinets gasdata](https://www.energidataservice.dk/tso-gas/GasDailyBalancingPrice) · [Kildens enheder og datafrekvens](https://api.energidataservice.dk/meta/dataset/GasDailyBalancingPrice)

Udtrækket havde 1.512 dagspriser med gyldig omregning og fuld dækning ved de 84 testudstedelser. På de samme 14.112 timer faldt MAE fra 36,30 øre/kWh i LightGBM-kontrollen til 35,90 med restlast og 35,64 med restlast og gas. Gas alene gav 36,54 øre/kWh. Den kombinerede model sænkede merprisen mod det faktisk billigste to-timers vindue fra 19,23 til 17,35 øre/kWh relativt til restlastmodellen. Sæsonbaselinen havde den laveste merpris på 14,69 øre/kWh.

I de 4.549 timer med forventet tysk restlast på mindst 33,26 GW faldt prisfejlen fra 46,08 til 41,69 øre/kWh, da gasprisen blev tilføjet restlasten. Den samlede prisgevinst var koncentreret i oktoberperioden. Restlastmodellen uden gas gav lavere prisfejl i de tre øvrige perioder.

### Samlet sammenligning af signaler

Den samlede test kombinerer LightGBM-kontrollens pris-, kalender- og vejrinput med restlast i DK1 og Tyskland og den tyske THE-gaspris. Tre varianter tilføjer NO2-magasinfyldning, senest kendte Skagerrak-kapacitet eller begge signaler. En anden sammenligning bruger på forhånd fastlagte vægte på 50/50 til at blande priskurven fra restlast og gas med henholdsvis sæsonbaselinen og baselinen med nyere prisprofil.

De fire tidligere testperioder genbruges for at sammenligne modellerne på de samme timeprognoser. Som ekstra kontrol udstedes fire prognoser 11.–14. november 2026. Deres leveringsdage overlapper ikke leveringsdagene i de fire tidligere testperioder. De fire nye udstedelser deler selv en del af de samme leveringstimer. De historiske antagelser om tilgængelighed for elpriser, gas, magasinstand og JAO-kapacitet er de samme som i de særskilte studier.

```bash
python -m scripts.compare_combined_signals --extend-capacity
python -m scripts.compare_combined_signals
```

Kommandoen genbruger pris- og vejrarkivet og de tidligere dataudtræk i `data/`. Den skriver `data/combined-signals-backtest.json` med separate resultater for de genbrugte perioder og novemberperioden.

På de 14.112 genbrugte testtimer gav restlast og gas en MAE på 35,64 øre/kWh. Med Skagerrak-kapacitet blev den 35,56 øre/kWh. Varianten med magasinstand og kapacitet gav 36,60 øre/kWh. Blandingen med den nyere prisprofil havde den laveste opladningsmerpris med 13,70 øre/kWh mod sæsonbaselinens 14,69 øre/kWh. Blandingen med sæsonbaselinen gav 16,74 øre/kWh i opladningsmerpris.

### Regional land- og havvind

Vindstudiet sammenligner den oprindelige prognose for samlet vind med to modeller, der beregner landvind og havvind separat. Den ene beholder de oprindelige vejrdata. Den anden får desuden vindhastighed i 100 meters højde ved 14 geografiske punkter og en effektvægtet, kubisk middelværdi inden for hver kategori. Vejrpunkterne repræsenterer grupper af møller. De danske vægte er beregnet ud fra aktive møller pr. 31. december 2025 i Energistyrelsens oktober 2026-udtræk. DK1 afgrænses via møllens tilknyttede kommune. De tyske vægte samler registreret effekt fra delstater og farvande ultimo 2025.

Alle modeller testes på de samme udstedelser og leveringsvinduer som gasstudiet. Ved hver simuleret udstedelse må vejret tidligst bruges otte timer efter initialiseringen af ECMWF-kørslen. Målte produktionsdata bliver først tilgængelige for træningsmodellen efter intervalslut plus 21 døgn i DK1 og to døgn i Tyskland. De oprindelige publiceringsversioner af de målte serier er ikke tilgængelige i udtrækkene. Prisforsøget beholder øvrige signaler, herunder THE-gaspris, og udskifter de to restlastestimater. Rapporten viser både fejl i vind og restlast, DK1-prisfejl og merprisen ved valg af to sammenhængende ladetimer.

I de 7.296 fælles måletimer i januar–oktober 2026 leverede havvind 47,0 % af vindenergien i DK1 og 20,8 % i Tyskland. I juli–oktober var andelene 51,1 % og 19,6 %. Opgørelsen tæller hver leveringstime én gang.

På de matchede leveringstimer sænkede den geografiske variant vindfejlen fra 1.019 til 923 MW i DK1 og fra 6.012 til 5.474 MW i Tyskland. Restlastens MAE faldt fra 1.039 til 956 MW i DK1 og fra 7.307 til 7.096 MW i Tyskland. For DK1 faldt restlastfejlen fra 913 til 780 MW på første prognosedøgn og fra 1.117 til 1.085 MW på syvende døgn.

På de 14.112 DK1-prisprognoser gav de tre selvstændige modeller en pris-MAE på henholdsvis 35,64, 35,61 og 36,06 øre/kWh. Merprisen for de valgte ladetimer var henholdsvis 17,35, 15,63 og 16,74 øre/kWh. Blandingen af den oprindelige restlastmodel og den nyere prisprofil havde stadig den laveste opladningsmerpris på 13,70 øre/kWh. Den geografiske variant er et backtestresultat i dette studie.

Kør nedenstående med de oprindelige spot- og vejrserier i PostgreSQL samt `data/residual-load-observations-source.json` og `data/gas-daily-energinet-source.json` fra restlast- og gasstudierne. Gem Energistyrelsens register som `data/wind-register-ens.xlsx`. De to ekstra Python-pakker bruges kun til at beregne danske kapacitetsvægte fra regnearket.

```bash
python -m pip install openpyxl pyproj
python -m scripts.compare_wind_regions --derive-dk1-capacity
python -m scripts.compare_wind_regions --prepare-run-list
python -m scripts.compare_wind_regions --download-observations
python -m scripts.compare_wind_regions --download-weather
python -m scripts.compare_wind_regions
```

Rapporten skrives til `data/regional-wind-backtest.json`. [Energinet](https://www.energidataservice.dk/tso-electricity/ProductionConsumptionSettlement) · [Fraunhofer ISE](https://api.energy-charts.info/) · [Energistyrelsens register](https://ens.dk/media/8748/download) · [Tysk landvindkapacitet](https://www.fachagentur-wind-solar.de/fileadmin/Veroeffentlichungen/Wind/Analysen/FA_Wind_Solar_Status_of_Onshore_Wind_Energy_Development_in_Germany_Year_2025.pdf) · [Tysk havvindkapacitet](https://www.windguard.com/year-2025.html) · [Open-Meteos arkiv](https://open-meteo.com/en/docs/single-runs-api)

På de 672 novembertimer gav blandingen med sæsonbaselinen den laveste MAE på 22,94 øre/kWh. Blandingen med den nyere prisprofil havde igen den laveste gennemsnitlige opladningsmerpris blandt modellerne med 18,85 øre/kWh mod 32,03 øre/kWh for sæsonbaselinen. Novemberprøven bygger på fire udstedelser og bruges som supplerende kontrol.

### Årsanalyse af realiserede DK1-prisdrivere

Fra 1. november 2025 til og med 31. oktober 2026 kobles 35.040 officielle kvarterspriser til 8.760 leveringstimer i DK1. Panelet samler målt land- og havvind, sol, forbrug og udveksling fra Energinet, tysk produktion og forbrug fra Fraunhofer ISE, daglige THE-gaspriser, danske og tyske kalenderdata samt ERA5-temperatur, vind, solindstråling og nedbør fra fire punkter. Tidsserierne forbindes i UTC. Kalenderen følger lokal tid.

De beskrivende sammenligninger justerer for måned, lokal time, weekend og helligdag. Prisregressionerne trænes på tidligere måneder og afprøves måned for måned fra maj til oktober 2026. De bruger de realiserede værdier for leveringstimen og er en analyse af historiske prisdrivere. En prognose ved udstedelsen skal i stedet bruge de på det tidspunkt kendte værdier og arkiverede prognoser. Realiseret flow påvirkes også af priser og markedsafvikling.

JAO-grænserne dækker Skagerrak, Konti-Skan, Storebælt, COBRA og grænsen til Tyskland i begge retninger. Analysen bruger den laveste offentliggjorte grænse inden for timen og beskriver grupper op til 10 % og fra 90 % af årets 95-percentil for den pågældende retning. Viking Link analyseres desuden ud fra Elexons REMIT-meldinger fra operatøren. De to retninger tæller kun én gang pr. berørt time. Meldingerne er anvendt i deres seneste historiske versioner. Prisforskellene beskriver de observerede perioder, og kan også afspejle øvrige markedsforhold.

Efter kalenderjustering var rangkorrelationen med DK1-prisen 0,80 for tysk restlast og 0,49 for DK1-restlast. Medianen var 54,45 EUR/MWh ved lav restlast i begge områder og 142,37 EUR/MWh ved høj restlast i begge, hvor lav og høj er de ydre kvartiler. På 4.417 afprøvningstimer faldt MAE fra 37,01 EUR/MWh med kalender alene til 23,24 med begge realiserede restlaster, 22,93 med restlast og gas og 22,72 med restlast, gas og vejr. Kapacitetsgrænser gav 22,97 EUR/MWh, når de blev lagt til restlast og gas. Viking Link havde 335 berørte timer ved planlagte indgreb og 19 ved uplanlagte indgreb i de fundne meldinger.

```bash
python -m scripts.analyze_dk1_drivers --read-spot-db  # valgfri, hvis de officielle priser findes i PostgreSQL
python -m scripts.analyze_dk1_drivers --download
python -m scripts.analyze_dk1_drivers --download-capacity
python -m scripts.analyze_dk1_drivers --download-viking
python -m scripts.analyze_dk1_drivers
```

Analysen genbruger `data/gas-daily-energinet-source.json` fra gasstudiet. Rå udtræk gemmes under `data/dk1-driver-sources/`, og rapporten skrives til `data/dk1-annual-driver-analysis.json`. [Energinets målinger](https://www.energidataservice.dk/tso-electricity/ProductionConsumptionSettlement) · [Energinets daglige gaspriser](https://www.energidataservice.dk/tso-gas/GasDailyBalancingPrice) · [Fraunhofer ISE](https://api.energy-charts.info/) · [Open-Meteo ERA5](https://open-meteo.com/en/docs/historical-weather-api) · [JAO Nordic](https://publicationtool.jao.eu/nordic/) · [Viking Links driftsmeldinger](https://www.viking-link.com/outages)

### Prognosetest efter årsanalysen

Prognosetesten bruger arkiverede ECMWF-kørsler, kalender, prisinformation fra udstedelsen og tidsforskudte THE-priser. Den sammenligner forventet DK1-restlast og tysk restlast hver for sig og samlet i ellers identiske DK1-modeller. Den prøver også senest kendte Skagerrak-grænser samt et gasled, der vokser med forventet tysk restlast over en tærskel fastlagt før juliperioden. De to metoder til at estimere restlast bruger samme træningsvinduer og vejrinput. Den direkte metode forudsiger restlast som en fortegnet størrelse, og komponentmetoden beregner restlast ud fra særskilte estimater for forbrug, vind og sol.

De planlagte sammenligninger dækker 84 udstedelser i juli–oktober og fire særskilte novemberudstedelser. De fire novemberudstedelser har indbyrdes overlappende leveringstimer og indgik også i det tidligere kombinationsstudie. Ladetallene sammenligner merprisen ved valg af to sammenhængende timer inden for de første 24, 48 eller 168 timer efter den normalt offentliggjorte day-ahead-periode. De beregnes på ren spotpris. Udgivelsen af målinger og gas samt den praktiske tilgængelighed af arkiveret vejr er modelleret som forsinkelser, hvor de oprindelige publiceringstider mangler.

Kør `python -m scripts.compare_prospective_restload` med pris- og vejrarkivet i PostgreSQL og de eksisterende restlast-, THE- og Skagerrak-udtræk i `data/`. Rapporten skrives til `data/prospective-restload-analysis.json`.

På de 14.112 timeprognoser fra juli–oktober faldt pris-MAE fra 36,30 øre/kWh i kontrollen til 35,77 med tysk restlast og gas, 35,64 med begge restlaster og gas, 35,56 med Skagerrak og 35,22 med gasleddet for høj tysk restlast. Sidstnævnte gav 30,74 øre/kWh på første døgn uden officielle priser og 38,44 på det syvende. Dens prisfordel var især synlig i oktober. Direkte træning gav en tysk restlastfejl på 7,66 GW mod 7,31 GW ved at estimere komponenterne separat.

Ved valg mellem 168 timer gav blandingen med den nyere prisprofil stadig den laveste gennemsnitlige merpris i hovedtesten på 13,70 øre/kWh. Blandingen med direkte restlast gav 6,60 øre/kWh ved valg mellem 48 timer mod 6,82 for den hidtidige blanding. I den korte novemberkontrol gav den direkte blanding 17,92 øre/kWh mod 18,85 ved 168 timer. Den novemberkontrol omfatter fire udstedelser.

### Spillerum ved bedre restlast- og kapacitetsdata

`python -m scripts.diagnose_restload_headroom` skriver `data/dk1-restload-headroom.json`. Forsøget sammenligner de samme juli–oktober-udstedelser og leveringstimer som prognosetesten. Alle viste forbedringer måles på fælles timer med komplette data i alle varianter. Varianterne indsætter målt tysk restlast, målt DK1-restlast, begge målinger, leveringsdøgnets endelige Skagerrak-grænser eller alle tre. Gasleddet beregnes igen, når tysk restlast udskiftes. Skagerrak-varianterne sammenlignes med en kontrol, der allerede bruger udstedelsens kendte Skagerrak-grænser for det førstkommende døgn.

Første del holder den trænede prismodel fast og udskifter input ved test. Anden del genoptræner kontroller og varianter på de samme historiske rækker med tilgængelige udgivelser ved træningsskæringen. Rapporten viser den absolutte fejl og forskellen til den relevante kontrol pr. periode, prognosedøgn og markedsforhold. Måledata i leveringstimen bruges til denne diagnose af spillerummet.

På 13.502 fælles timeprognoser reducerede målt tysk restlast MAE fra 34,64 til 32,63 øre/kWh ved direkte udskiftning. I den genoptrænede sammenligning var tallene 36,28 og 28,67 øre/kWh. Målt DK1-restlast alene gav 34,79, og begge realiserede restlaster gav 28,05 øre/kWh. Leveringsdøgnets Skagerrak-kapacitet ændrede fejlen fra 36,67 til 36,82 øre/kWh i den genoptrænede sammenligning og forbedrede fejlen med 1,71 øre/kWh i delgruppen med senest kendt importgrænse på højst 1.000 MW. Ved målt tysk restlast var gevinsten 4,91 øre/kWh på første døgn og 9,24 på syvende døgn. Disse tal bygger på efterfølgende målte data.

### Isoleret test af tysk vind i DK1-prognosen

`python -m scripts.compare_german_wind_price` bruger de samme fire juli–oktober-vinduer og sammenligner den oprindelige tyske vindprognose, regionalt vægtet tysk land- og havvind, en fast 50/50-blanding og en blanding tilpasset den seneste fejl pr. horisont. Den tilpassede regionale andel vælges blandt 0, 25, 50, 75 og 100 % for døgn 1–2, 3–5 og 6–7. Tilpasningen ser 56 udstedelsesdøgn tilbage, kræver mindst 14 leveringsdøgn og bruger kun målinger med leveringsslut plus to døgn før udstedelsen. Ved manglende regionalt vejr bruges den oprindelige vindprognose. Gasleddet beregnes fra den restlast, vindprognosen giver.

Rapporten `data/german-wind-dk1-price.json` adskiller de historiske pris- og opladningstests fra en følsomhedstest, hvor den oprindelige prismodel får målt tysk vind, sol eller forbrug et ad gangen. De øvrige signaler i følsomhedstesten kommer fra deres oprindelige prognose.

Regional tysk vind sænkede vind-MAE fra 6,01 til 5,47 GW, men pris-MAE steg fra 35,22 til 35,54 øre/kWh. Varianten gav bedre pris-MAE i juli og september og højere pris-MAE i august og oktober. Den faste og den tilpassede vindblanding gav 35,84 og 35,88 øre/kWh. Den tilpassede opladningsblanding sænkede opladningsmerprisen på 24 timer fra 4,13 til 3,88 øre/kWh, mens den oprindelige blanding var bedst ved 168 timer med 13,70 øre/kWh. I følsomhedstesten på 13.740 fælles timer ændrede målt tysk vind pris-MAE fra 35,07 til 33,90 øre/kWh. Målt tysk sol og forbrug gav henholdsvis 34,72 og 34,74 øre/kWh.

### Vinduenighed som prissignal og mål for usikkerhed

Kør `python -m scripts.compare_wind_disagreement --download-november` og derefter `python -m scripts.compare_wind_disagreement`. Forsøget sammenligner den oprindelige prismodel, en model med begge tyske vindprognoser og en model, der desuden får den fortegnede og absolutte forskel. De fire juli–oktober-vinduer bruges til historisk sammenligning. De fem udstedelser 11.–15. november har en separat leveringsperiode. Fire af dem har tidligere været brugt til andre modeltests, og de fem prognoser deler flere leveringstimer.

I risikoanalysen sammenlignes de højeste og laveste vindafvigelser inden for tre prognosehorisonter og to niveauer af forventet tysk restlast. Grænserne er 25- og 75-percentilen i tidligere prognoser. De empiriske 80 %-intervaller bygger på de tidligere prognosefejl, hvis levering plus to døgn ligger før novembertestens første udstedelse. Rapporten `data/wind-disagreement-dk1.json` sammenligner faktisk dækning, gennemsnitlig intervalbredde og intervalscore på de samme timer.

På de 14.112 timer fra juli–oktober var MAE 35,22 øre/kWh for referencen, 35,85 med begge vindprognoser og 36,04 med forskellen oveni. På 840 novembertimer var tallene 40,47, 41,01 og 40,64. Stor vinduenighed hang sammen med højere fejl i juli–oktober, mens novemberprøven viste næsten samme fejl ved stor og lille forskel. Intervaldækningen steg i november fra 62,9 % til 66,1 % med vinduenighed, målt på 828 fælles timer. Den nominelle dækning var 80 %.

På alle fem novemberudstedelser faldt opladningsmerprisen for syvdøgnsblandingen fra 30,25 til 16,45 øre/kWh med vinduenighed. Forskellen stammer især fra udstedelsen 15. november, hvor merprisen faldt fra 75,85 til 3,89 øre/kWh. På de øvrige fire udstedelser var den gennemsnitlige merpris henholdsvis 18,85 og 19,59 øre/kWh.

### Forsøg med leveringstime og kendt DK1-pris

Open-Meteo angiver solindstråling som et gennemsnit og nedbør som en sum for timen **før** kildens tidsstempel. En måling kl. 12 UTC gælder derfor kl. 11–12 UTC. Temperatur og vind bruger fortsat kildens tid. Det gælder både i indsamlingen og ved læsning af tidligere gemte vejrrækker. Hver gammel model kan genbruge sin oprindelige tidsplacering (`source_hour_v1`). En nytrænet model og dens arkiverede prognoser angiver `delivery_hour_v2` for de korrigerede leveringstimer. [Open-Meteos feltdefinitioner](https://open-meteo.com/en/docs#hourly_parameter_definition)

Med `AUTO_TRAIN=true` kører workeren forsøget hver mandag kl. 04.15 dansk tid. Det bruger den første arkiverede DK1-udstedelse pr. dansk dato, op til 42 træningsdatoer og derefter syv testdatoer. Den sidste testudstedelse får tid til at få officielle priser for alle syv prognosedøgn. Hver kørsel gemmes i PostgreSQL som jobbet `weather-curve-study`. Den seneste vises under **Prognosepræcision** og i `/api/v1/health`. Forsøget træner sine egne modeller og vælger ingen ny produktionsmodel.

De fire varianter bruger den samme LightGBM-opsætning og de samme leveringstimer.

1. **Kontrol** bruger den oprindelige tidsplacering af vejret.
2. **Rettet vejr** ændrer alene tidsplaceringen af sol og nedbør.
3. **Kendt DK1-kurve** tilføjer det senest kendte komplette danske spotdøgn til kontrollen. Modellen får døgnets gennemsnit, prisen på samme lokale klokkeslæt, den højeste timepris kl. 17–22 og afstanden til måldøgnet.
4. **DK1-kurve og tysk prisforskel** tilføjer forskellen DK1 minus DE for både døgnet og klokkeslættet. Det kræver en komplet tysk priskurve for samme leveringsdato.

En kurve må kun bruges til efterfølgende leveringsdatoer, og hver revision skal være hentet senest ved prognosens udstedelse. Tilbagefyldte priser og vejrkørsler hentet senere kan derfor ikke tilføjes til et historisk input. Hvert evalueret døgn skal ligge inden for prognosens 168 timer, have været helt ukendt ved udstedelsen og have officielle priser for alle sine 23, 24 eller 25 timer. For hvert prognosedøgn viser rapporten den gennemsnitlige absolutte prisfejl og tabt spotprisspænd i øre/kWh. Spændet sammenlignes med det bedste mulige valg af to sammenhængende ladetimer efterfulgt af to afladetimer samme døgn. Beregningen ser alene på spotprisen.

En variant kræver mindst 14 brugbare udstedelsesdatoer til træning og syv senere til test. Rapporten oplyser dækningen og markerer et utilstrækkeligt arkiv med `insufficient_archive`. Udstedelser kan dele leveringstimer. En ny uge tilføjer derfor færre uafhængige observationer end antallet af timeprognoser antyder.

I Coolifys workerterminal kan en valgfri historisk periode afprøves med følgende kommando. `--holdout-start` er den første danske udstedelsesdato i testen. `--as-of` fastfryser, hvornår officielle testpriser senest må være hentet. Kommandoen læser databasen og udskriver JSON.

```sh
python -m scripts.compare_weather_curve --holdout-start 2026-11-30 --fit-days 42 --holdout-days 7 --as-of 2026-12-01T00:48:00Z
```
