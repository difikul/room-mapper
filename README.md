# 🏠 Room Mapper — 3D Scanner místnosti

Lokální aplikace pro 3D skenování místnosti pomocí **webkamery** (monokulární depth estimation) a **Wi-Fi fingerprintingu** (relativní pozicování).

## Jak to funguje

1. **Webkamera + MiDaS** — neuronová síť odhadne hloubku z každého snímku a vytvoří 3D mračno bodů (point cloud)
2. **Wi-Fi RSSI** — skenuje okolní Wi-Fi sítě a jejich sílu signálu, aby odhadl relativní pozici notebooku mezi snímky
3. **Three.js** — zobrazí výsledný 3D model v prohlížeči s možností otáčení, zoomování a exportu

## Požadavky

- Python 3.9+
- Webkamera (vestavěná v NTB stačí)
- Wi-Fi adaptér (standardní v každém NTB)
- ~2 GB volného místa (pro PyTorch model)

## Instalace

```bash
# Stáhni nebo rozbal projekt
cd room-mapper

# Vytvoř virtuální prostředí (doporučeno)
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Nainstaluj závislosti
pip install -r requirements.txt
```

### Poznámky k instalaci PyTorch

Pokud máš **NVIDIA GPU** a chceš rychlejší zpracování:
```bash
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Na **CPU** (pomalejší, ale funguje na každém NTB):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Spuštění

```bash
python app.py
```

Otevři prohlížeč na: **http://localhost:5000**

## Ovládání

1. **Inicializuj systém** — klikni na tlačítko, model se stáhne a načte (~30 sekund poprvé)
2. **Namiř notebook** — otoč notebook směrem ke stěně/rohu místnosti
3. **Zachyť snímek** — klikni 📸, aplikace:
   - Pořídí fotku z webkamery
   - Spočítá depth mapu (AI odhad hloubky)
   - Naskenuje Wi-Fi sítě pro pozicování
   - Přidá body do 3D modelu
4. **Opakuj** — posuň se o krok a zachyť další snímek (ideálně 10-20 snímků z různých úhlů)
5. **Export** — stáhni výsledek jako PLY soubor (otevřitelný v MeshLab, Blender, CloudCompare)

### 3D Viewer ovládání
- **Myš** — otáčení pohledu
- **Scroll** — zoom
- **Shift + myš** — posun
- **Reset pohled** — vrátí kameru do výchozí pozice

## Struktura projektu

```
room-mapper/
├── app.py              # Flask server, API endpointy
├── wifi_scanner.py     # Wi-Fi RSSI skenování (Windows/Linux)
├── depth_estimator.py  # MiDaS depth estimation + point cloud
├── templates/
│   └── index.html      # Three.js 3D viewer UI
├── requirements.txt
└── README.md
```

## Konfigurace

V `app.py` na začátku souboru:

| Proměnná | Default | Popis |
|----------|---------|-------|
| `CAMERA_ID` | `0` | ID webkamery (0 = výchozí) |
| `MODEL_TYPE` | `MiDaS_small` | Model: `MiDaS_small` (rychlý) nebo `DPT_Hybrid` (přesnější) |
| `MAX_DEPTH_M` | `5.0` | Maximální hloubka v metrech |
| `DOWNSAMPLE` | `4` | Downsample faktor (nižší = více bodů, pomalejší) |
| `APP_PORT` | `5000` | Port serveru |

## Omezení a tipy

- **Depth estimation je relativní** — MiDaS odhaduje relativní hloubku, ne přesné metry. 3D model bude mít přibližné proporce, ale nebude metricky přesný.
- **Wi-Fi pozicování je hrubé** — RSSI dává pouze přibližný odhad vzdálenosti. Slouží hlavně k rozlišení, že jsi se pohnul.
- **Lepší výsledky** — dostatek světla, pomalé pohyby, snímky s překryvem ~30-50%
- **DPT_Hybrid** — přesnější, ale pomalejší (~2-3× na CPU). Doporučeno s GPU.
- **Export do PLY** — výsledný point cloud můžeš otevřít v MeshLab nebo Blender a dál zpracovávat (mesh reconstruction, texturování)

## Technologie

- **MiDaS** (Intel ISL) — monokulární depth estimation
- **OpenCV** — zpracování obrazu, webkamera
- **PyTorch** — inference neuronové sítě
- **Flask** — lokální web server
- **Three.js** — 3D vizualizace v prohlížeči
- **Wi-Fi RSSI** — signal strength fingerprinting (netsh/nmcli)
