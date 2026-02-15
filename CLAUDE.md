# Room Mapper — 3D Scanner místnosti

## O projektu

Lokální desktopová aplikace pro 3D skenování místnosti pomocí běžného notebooku. Kombinuje dva přístupy:

1. **Monokulární depth estimation** (MiDaS neural network) — z každého snímku webkamery odhadne hloubkovou mapu a převede ji na 3D point cloud
2. **Wi-Fi RSSI fingerprinting** — skenuje okolní Wi-Fi sítě a z rozdílů síly signálu mezi snímky odhaduje relativní změnu pozice notebooku

Výsledkem je interaktivní 3D mračno bodů (point cloud) zobrazené v prohlížeči přes Three.js, které aproximuje tvar místnosti.

## Architektura

```
room-mapper/
├── app.py              # Flask server — API endpointy, orchestrace
├── wifi_scanner.py     # Wi-Fi RSSI sken — cross-platform (Windows: netsh, Linux: nmcli/iwlist)
├── depth_estimator.py  # MiDaS depth estimation + konverze na point cloud (PyTorch)
├── templates/
│   └── index.html      # Frontend — Three.js 3D viewer, scanner UI, MJPEG video feed
├── requirements.txt    # flask, opencv-python, torch, torchvision, timm, numpy
└── README.md
```

## Technický stack

- **Backend:** Python 3.9+, Flask (lokální server na localhost:5000)
- **AI model:** MiDaS (intel-isl/MiDaS přes torch.hub) — varianty MiDaS_small (rychlý, CPU) a DPT_Hybrid (přesnější, GPU)
- **Kamera:** OpenCV VideoCapture, MJPEG stream do prohlížeče
- **Wi-Fi:** subprocess volání systémových nástrojů (netsh na Windows, nmcli/iwlist na Linuxu)
- **Frontend:** Single-page HTML s inline JS/CSS, Three.js r128 (CDN), vlastní orbit controls
- **Export:** PLY formát (ASCII point cloud)

## Klíčové koncepty

### Depth → Point Cloud pipeline
1. Webcam frame (640×480 BGR) → MiDaS transform → inverzní depth mapa (0-1)
2. Back-projection přes odhadované camera intrinsics (FOV ~60°) → 3D body [x, y, z]
3. Downsample faktor 4 (každý 4. pixel) pro výkon
4. Barvy z originálního RGB snímku

### Wi-Fi pozicování
- Každý capture obsahuje Wi-Fi fingerprint {bssid: {ssid, rssi, distance_m}}
- Mezi captures se počítá `estimate_position_change()` — skalární skóre 0-1 z rozdílu RSSI společných AP
- Toto skóre se hrubě převádí na position offset pro zarovnání point cloudů v prostoru
- POZOR: současná implementace offsetu je velmi zjednodušená (lineární posun v Z + Wi-Fi change v X). Toto je hlavní oblast pro zlepšení.

### API endpointy
- `GET /` — UI
- `GET /video_feed` — MJPEG stream z kamery
- `GET /api/status` — stav systému (model loaded, camera, počet captures)
- `POST /api/init` — lazy init modelu + kamery
- `POST /api/capture` — zachytí frame, spočítá depth, Wi-Fi sken, vrátí preview + stats
- `GET /api/pointcloud` — kompletní point cloud ze všech captures (JSON)
- `POST /api/reset` — smaže captures
- `GET /api/export_ply` — stáhne PLY soubor
- `GET /api/wifi_scan` — standalone Wi-Fi sken

## Známé limity a oblasti pro zlepšení

### Priorita 1 — Zarovnání point cloudů
Aktuálně se point cloudy z jednotlivých snímků skládají s hrubým lineárním offsetem. Lepší přístup by byl:
- ICP (Iterative Closest Point) registrace mezi překrývajícími se cloudy
- Feature matching (ORB/SIFT) mezi po sobě jdoucími snímky pro odhad relativní transformace kamery
- Visual odometry nebo jednoduchý SLAM pipeline

### Priorita 2 — Wi-Fi triangulace
Aktuální Wi-Fi modul dává jen skalární "změnu pozice". Vylepšení:
- Trilateration z ≥3 AP s známou pozicí
- Kalibrace: uživatel označí pozici 2-3 AP, pak se počítá skutečná pozice
- Kombinace Wi-Fi pozice s visual odometry jako fúze senzorů

### Priorita 3 — Kvalita point cloudu
- Filtrování outlierů (statistical outlier removal)
- Poisson/Ball Pivoting mesh reconstruction z point cloudu
- Lepší depth model (Depth Anything v2 místo MiDaS)
- Exposure/white balance normalizace mezi snímky

### Priorita 4 — UX
- Auto-capture mode (časovač nebo detekce dostatečného posunu)
- Progress indicator kolik místnosti je pokryto
- Undo posledního capture
- Nastavení parametrů v UI (max depth, downsample, model type)

## Konvence

- Jazyk kódu: angličtina (proměnné, funkce, komentáře)
- Jazyk UI: čeština
- Jazyk README/docs: čeština
- Všechny print logy mají prefix v hranatých závorkách: `[WiFi]`, `[Depth]`, `[App]`, `[Camera]`
- Point cloud souřadnice: X = doprava, Y = nahoru, Z = směrem ke kameře (OpenGL konvence)
- Frontend je single-file (HTML + inline CSS/JS), nepoužívá build tools

## Cílový hardware

Primární cíl: starší notebook s integrovanou webkamerou a Wi-Fi, bez dedikované GPU. Aplikace musí fungovat rozumně na CPU (MiDaS_small). GPU podpora je bonus.

## Jak spustit

```bash
python -m venv venv && source venv/bin/activate  # nebo venv\Scripts\activate na Windows
pip install -r requirements.txt
python app.py
# → http://localhost:5000
```
