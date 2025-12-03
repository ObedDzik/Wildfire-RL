
"""
Uses OSM to create a pixel map of an area.
"""

import numpy as np
import requests
from PIL import Image, ImageDraw
from pyproj import Transformer
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import transform

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OUTPUT_SIZE = 256

# Color map for classes
# COLORS = {
#     "water": (28, 107, 183, 255),
#     "human": (192, 192, 192, 255),
#     "plant": (34, 139, 34, 255),
#     "natural": (210, 180, 140, 255),
#     "background": (34, 139, 34, 255),
#     "fire": (255, 165, 0, 255),
#     "burnt": (0, 0, 0, 255),
#     "action": (255, 0, 255, 255),    
# }

COLORS = {
    "water": (28, 107, 183, 255),
    "forest": (34, 139, 34, 255),
    "structure": (192, 192, 192, 255),
    "fire": (255, 165, 0, 255),
    "burnt": (0, 0, 0, 255),
    "action": (255, 0, 255, 255),
    "background": (34, 139, 34, 255),
}


def meters_from_km(km):
    return km * 1000.0


def make_square_bbox(lat, lon, width_km):
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    inv_transformer = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    cx, cy = transformer.transform(lon, lat)
    half = meters_from_km(width_km) / 2
    minx, miny, maxx, maxy = cx - half, cy - half, cx + half, cy + half
    minlon, minlat = inv_transformer.transform(minx, miny)
    maxlon, maxlat = inv_transformer.transform(maxx, maxy)
    return (minlat, minlon, maxlat, maxlon), (minx, miny, maxx, maxy)


def build_overpass_query(bbox_latlon):
    minlat, minlon, maxlat, maxlon = bbox_latlon
    bbox_str = f"{minlat},{minlon},{maxlat},{maxlon}"
    return f"""
    [out:json][timeout:180];
    (
      way({bbox_str});
      relation({bbox_str});
    );
    out body geom;
    >;
    out skel qt;
    """


def fetch_osm_geojson(bbox_latlon):
    query = build_overpass_query(bbox_latlon)
    resp = requests.post(OVERPASS_URL, data={"data": query}, timeout=300)
    resp.raise_for_status()
    return resp.json()


def element_to_shape(el):
    tags = el.get("tags", {})
    geom = None
    if "geometry" in el and el["geometry"]:
        coords = [(c["lon"], c["lat"]) for c in el["geometry"]]
        if len(coords) >= 3 and coords[0] == coords[-1]:
            try:
                geom = Polygon(coords)
            except Exception:
                geom = None
        elif el["type"] == "node" and len(coords) == 1:
            geom = Point(coords[0])
        else:
            try:
                geom = LineString(coords)
            except Exception:
                geom = None
    return geom, tags, el.get("type")


def classify_tags(tags, geom=None):
    if not tags or geom is None:
        return "plant"  # default

    if "highway" in tags:
        return None

    # WATER
    if tags.get("natural") == "water" or tags.get("water") in (
        "lake",
        "reservoir",
        "pond",
    ):
        return "water"
    if tags.get("waterway") in ("river", "riverbank"):
        try:
            if geom.is_valid:
                if (
                    geom.geom_type == "Polygon"
                    and geom.bounds[2] - geom.bounds[0] > 0.001
                ):
                    return "water"
                elif geom.geom_type == "LineString" and geom.length > 0.001:
                    return "water"
        except Exception:
            pass
        return "plant"  # small streams default

    # PLANT
    if tags.get("landuse") in ("forest", "orchard", "vineyard", "meadow", "grass"):
        return "plant"
    if tags.get("natural") in ("wood", "scrub", "heath", "grassland"):
        return "plant"
    if tags.get("landcover") in ("grass", "trees", "scrub"):
        return "plant"
    if tags.get("wetland") in ("swamp", "bog", "marsh"):
        return "plant"

    # HUMAN
    if tags.get("building") is not None:
        return "human"

    # NATURAL non-plant
    if tags.get("natural") in ("bare_rock", "scree", "sand", "glacier"):
        if geom.is_valid and geom.area > 0.00001:
            return "natural"
        else:
            return "plant"
    if tags.get("landcover") in ("bare_rock", "sand"):
        if geom.is_valid and geom.area > 0.00001:
            return "natural"
        else:
            return "plant"

    return "plant"  # default


def rasterize_to_class_array(shapes_by_class, merc_bbox, n=OUTPUT_SIZE):
    """
    Convert geometry into an n x n array of class strings, filling polygons fully.
    """
    minx, miny, maxx, maxy = merc_bbox
    array = np.full((n, n), "background", dtype=object)

    def to_pixels(x, y):
        px = int((x - minx) / (maxx - minx) * (n - 1))
        py = int((maxy - y) / (maxy - miny) * (n - 1))
        return px, py

    for cls in ["natural", "plant", "water", "human"]:
        for geom in shapes_by_class[cls]:
            if geom.is_empty:
                continue

            # Handle Polygon / MultiPolygon
            polygons = (
                [geom]
                if geom.geom_type == "Polygon"
                else list(geom.geoms) if geom.geom_type == "MultiPolygon" else []
            )

            for poly in polygons:
                # Convert exterior to pixel coordinates
                poly_pixels = [to_pixels(x, y) for x, y in poly.exterior.coords]
                # Create a mask image for filling
                mask = Image.new("L", (n, n), 0)
                ImageDraw.Draw(mask).polygon(poly_pixels, fill=1)
                mask_array = np.array(mask)
                array[mask_array == 1] = cls

                # Fill interiors (holes) with background
                for interior in poly.interiors:
                    hole_pixels = [to_pixels(x, y) for x, y in interior.coords]
                    ImageDraw.Draw(mask).polygon(hole_pixels, fill=0)
                    mask_array = np.array(mask)
                    array[mask_array == 0] = "background"

            # Handle LineString as before
            if geom.geom_type == "LineString":
                for x, y in geom.coords:
                    px, py = to_pixels(x, y)
                    px = np.clip(px, 0, n - 1)
                    py = np.clip(py, 0, n - 1)
                    array[py, px] = cls

    return array


def class_array_to_image(class_array):
    """
    Vectorized replacement for the nested-loop class->RGB mapping.
    Behaves exactly like the original version but much faster.
    """
    n = class_array.shape[0]

    # Build a NumPy array of RGB colors for each label
    labels = list(COLORS.keys())
    colors = np.array([COLORS[label][:3] for label in labels], dtype=np.uint8)  # ignore alpha

    # Build lookup dict from label -> index in colors array
    label_to_idx = {label: i for i, label in enumerate(labels)}

    # Create a 2D array of indices
    idx_array = np.full(class_array.shape, label_to_idx.get("background", 0), dtype=np.int32)
    for label, idx in label_to_idx.items():
        mask = class_array == label
        idx_array[mask] = idx

    # Map indices to RGB colors
    img_array = colors[idx_array]  # shape (n, n, 3)

    # Convert to PIL image
    return Image.fromarray(img_array, mode="RGB")

def numerical_array_to_string_grid(num_array):
    # classes = {0: 'water', 1: 'plant', 2: 'human', 3: 'fire', 4: 'burnt', 5:'action'}
    classes = {
        0: "water",
        1: "forest",
        2: "structure",
        3: "fire",
        4: "burnt",
        5: "action",
    }
    string_grid = np.vectorize(lambda x: classes[x])(num_array)
    return string_grid


def numerical_array_to_grayscale(num_array, max_val=10):
    """
    Convert a numerical array to a grayscale image assuming values in [0, max_val].
    
    Args:
        num_array (np.ndarray): 2D numerical array.
        max_val (float): Maximum value in the array (default=10).
        
    Returns:
        PIL.Image.Image: Grayscale image.
    """
    # Clip values to [0, max_val] just in case
    num_array = np.clip(num_array, 0, max_val)
    
    # Normalize to [0, 255]
    gray_array = (num_array / max_val * 255).astype(np.uint8)
    
    # Convert to PIL grayscale image
    return Image.fromarray(gray_array, mode="L")

def fetch_and_rasterize(lat, lon, width_km=50):
    bbox_latlon, merc_bbox = make_square_bbox(lat, lon, width_km)
    data = fetch_osm_geojson(bbox_latlon)
    elements = data.get("elements", [])

    shapes_by_class = {k: [] for k in COLORS.keys()}

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    minx, miny, maxx, maxy = merc_bbox
    bbox_poly = box(minx, miny, maxx, maxy)

    for el in elements:
        geom, tags, _ = element_to_shape(el)
        if geom is None:
            continue
        cls = classify_tags(tags, geom)
        if cls is None:
            continue
        try:
            geom = transform(lambda x, y: transformer.transform(x, y), geom)
        except Exception:
            continue
        geom = geom.intersection(bbox_poly)
        if geom.is_empty:
            continue
        if geom.geom_type == "MultiPolygon":
            shapes_by_class[cls].extend(geom.geoms)
        else:
            shapes_by_class[cls].append(geom)

    class_array = rasterize_to_class_array(shapes_by_class, merc_bbox, n=OUTPUT_SIZE)
    img = class_array_to_image(class_array)
    return class_array, img


if __name__ == "__main__":
    lat = 46.532889
    lon = -81.024972
    width_km = 50

    class_array, img = fetch_and_rasterize(lat, lon, width_km)
    img.save("osm_class_array.png")