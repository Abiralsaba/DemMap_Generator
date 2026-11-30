# Custom DEM Maps (`dems/`)

Anyone can add their own Digital Elevation Model (DEM) map here and run the 3D terrain & autonomous path simulation on it.

## Supported Formats
- **GeoTIFF** (`.tif`, `.tiff`)
- **ESRI ASCII Grid** (`.asc`, `.grd`)
- **NumPy 2D Array** (`.npy`)
- **CSV / Text Grid** (`.csv`, `.txt`)
- **Heightmap Image** (`.png`, `.jpg`, `.jpeg`)

## How to Add Your Own DEM

### Option 1 — CLI Add Command (Recommended)
```bash
# Open a file picker to select and save your DEM into dems/
python3 main.py --add-dem

# Or pass a file path directly with an optional custom name
python3 main.py --add-dem /path/to/my_terrain.tif --dem-name my_terrain
```

### Option 2 — Inside the Interactive PyVista Window
While running `python3 main.py`:
- Click the **Add DEM** button (bottom-left) or press **`O`** on your keyboard to pick any DEM file from your computer and load it live into the 3D scene.

### Option 3 — Drop a File Directly Into `dems/`
Copy any supported DEM file into `dems/`, then run:
```bash
python3 main.py --list-dems
python3 main.py --dem your_file_name
```
