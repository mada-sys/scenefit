from fastapi import FastAPI, File, UploadFile, Form
from fastapi.staticfiles import StaticFiles
import shutil
import os
import cv2
import numpy as np
from sklearn.cluster import KMeans
from fashn_human_parser import FashnHumanParser
from fastapi.middleware.cors import CORSMiddleware

from app.garment_db import (
    load_garment_database,
    find_garments_by_subcategory,
    get_all_subcategories,
)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
UPLOAD_FOLDER = "uploads"
ANNOTATED_FOLDER = "annotated"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(ANNOTATED_FOLDER, exist_ok=True)

app.mount("/uploads", StaticFiles(directory=UPLOAD_FOLDER), name="uploads")
app.mount("/annotated", StaticFiles(directory=ANNOTATED_FOLDER), name="annotated")

parser = FashnHumanParser()

LABELS = {
    0: "background",
    1: "face",
    2: "hair",
    3: "top",
    4: "dress",
    5: "skirt",
    6: "pants",
    7: "belt",
    8: "bag",
    9: "hat",
    10: "scarf",
    11: "glasses",
    12: "arms",
    13: "hands",
    14: "legs",
    15: "feet",
    16: "torso",
    17: "jewelry",
}


@app.get("/")
def root():
    return {"message": "SceneFit backend is running 🔥"}


@app.get("/garments")
def get_garments():
    garments = load_garment_database()
    return {
        "count": len(garments),
        "items": garments
    }


@app.get("/garments/{subcategory}")
def get_garments_by_subcategory(subcategory: str):
    items = find_garments_by_subcategory(subcategory)
    return {
        "subcategory": subcategory,
        "count": len(items),
        "items": items
    }


@app.get("/garment-types")
def get_types():
    return {
        "types": get_all_subcategories()
    }


def extract_colors(image_path, k=3):
    image = cv2.imread(image_path)
    image = cv2.resize(image, (200, 200))
    image = image.reshape((-1, 3))

    kmeans = KMeans(n_clusters=k, n_init=10)
    kmeans.fit(image)

    colors = kmeans.cluster_centers_.astype(int)
    return colors.tolist()


def calculate_color_score(colors):
    score = 10
    diffs = []

    for i in range(len(colors)):
        for j in range(i + 1, len(colors)):
            diff = sum(abs(colors[i][c] - colors[j][c]) for c in range(3))
            diffs.append(diff)

    avg_diff = sum(diffs) / len(diffs) if diffs else 0

    if avg_diff < 50:
        score -= 2

    if avg_diff > 400:
        score -= 2

    if len(colors) > 4:
        score -= 1

    return max(score, 0)


def generate_color_feedback(score):
    if score >= 8:
        return "Culorile sunt bine echilibrate si armonioase 👍"
    elif score >= 5:
        return "Outfit decent, dar combinatia de culori poate fi imbunatatita."
    else:
        return "Culorile nu se potrivesc prea bine. Incearca o paleta mai simpla."


def parse_fashion_items(image_path):
    segmentation = parser.predict(image_path)
    unique_ids = np.unique(segmentation).tolist()
    detected_labels = [LABELS[i] for i in unique_ids if i in LABELS and i != 0]
    return segmentation, detected_labels


def save_segmentation_overlay(image_path, segmentation):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    color_map = {
        0: (0, 0, 0),
        1: (255, 220, 200),
        2: (120, 80, 40),
        3: (255, 0, 0),       # top
        4: (255, 0, 255),     # dress
        5: (255, 165, 0),     # skirt
        6: (0, 0, 255),       # pants
        7: (255, 255, 0),     # belt
        8: (0, 255, 0),       # bag
        9: (128, 0, 128),     # hat
        10: (0, 255, 255),    # scarf
        11: (180, 255, 180),  # glasses
        12: (200, 100, 100),  # arms
        13: (220, 180, 160),  # hands
        14: (160, 100, 80),   # legs
        15: (100, 255, 255),  # feet
        16: (180, 180, 180),  # torso
        17: (255, 215, 0),    # jewelry
    }

    overlay = np.zeros_like(image)
    for class_id, color in color_map.items():
        overlay[segmentation == class_id] = color

    blended = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)

    annotated_filename = f"parsed_{os.path.basename(image_path)}"
    annotated_path = os.path.join(ANNOTATED_FOLDER, annotated_filename)

    blended_bgr = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
    cv2.imwrite(annotated_path, blended_bgr)

    return annotated_path


def build_fashion_summary(detected_labels):
    labels_set = set(detected_labels)

    return {
        "top_present": "top" in labels_set,
        "bottom_present": ("pants" in labels_set or "skirt" in labels_set),
        "pants_present": "pants" in labels_set,
        "skirt_present": "skirt" in labels_set,
        "dress_present": "dress" in labels_set,
        "bag_present": "bag" in labels_set,
        "hat_present": "hat" in labels_set,
        "glasses_present": "glasses" in labels_set,
        "belt_present": "belt" in labels_set,
        "jewelry_present": "jewelry" in labels_set,
        "accessories": [
            item for item in detected_labels
            if item in {"bag", "hat", "scarf", "glasses", "jewelry", "belt"}
        ]
    }


def calculate_body_exposure(segmentation):
    total_pixels = segmentation.size

    torso_pixels = int((segmentation == 16).sum())
    arms_pixels = int((segmentation == 12).sum())
    legs_pixels = int((segmentation == 14).sum())

    top_pixels = int((segmentation == 3).sum())
    dress_pixels = int((segmentation == 4).sum())
    skirt_pixels = int((segmentation == 5).sum())
    pants_pixels = int((segmentation == 6).sum())

    torso_ratio = torso_pixels / total_pixels
    arms_ratio = arms_pixels / total_pixels
    legs_ratio = legs_pixels / total_pixels
    covered_ratio = (top_pixels + dress_pixels + skirt_pixels + pants_pixels) / total_pixels

    exposure_score = 0
    reasons = []

    if torso_ratio > 0.08:
        exposure_score += 2
        reasons.append("Zona torso este destul de vizibila.")

    if legs_ratio > 0.20:
        exposure_score += 2
        reasons.append("Picioarele sunt foarte vizibile.")

    if arms_ratio > 0.12:
        exposure_score += 1
        reasons.append("Bratele sunt destul de vizibile.")

    if covered_ratio > 0.30:
        exposure_score -= 2
        reasons.append("Outfitul are o acoperire buna per total.")

    if pants_pixels > 0:
        exposure_score -= 1
        reasons.append("Pantalonii cresc gradul de acoperire.")

    if dress_pixels > 0:
        exposure_score -= 1
        reasons.append("Rochia ajuta la acoperire si coeziune.")

    exposure_score = max(0, exposure_score)

    if exposure_score >= 4:
        exposure_level = "revealing"
    elif exposure_score >= 2:
        exposure_level = "moderate"
    else:
        exposure_level = "covered"

    details = {
        "torso_ratio": round(torso_ratio, 3),
        "arms_ratio": round(arms_ratio, 3),
        "legs_ratio": round(legs_ratio, 3),
        "covered_ratio": round(covered_ratio, 3),
    }

    return exposure_score, exposure_level, reasons, details


def infer_top_type(fashion_summary, exposure_level):
    garments = load_garment_database()

    if not fashion_summary["top_present"]:
        return None

    candidates = [g for g in garments if g["label"] == "top"]

    if not candidates:
        return None

    if exposure_level == "revealing":
        for g in candidates:
            if g["subcategory"] == "bra":
                return g

    if exposure_level == "moderate":
        for g in candidates:
            if g["subcategory"] == "bodysuit":
                return g

    for preferred in ["shirt", "blouse", "tshirt"]:
        for g in candidates:
            if g["subcategory"] == preferred:
                return g

    return candidates[0]


def estimate_garment_type(detected_labels, fashion_summary, exposure_details):
    legs_ratio = exposure_details["legs_ratio"]
    torso_ratio = exposure_details["torso_ratio"]

    if fashion_summary["dress_present"]:
        if legs_ratio > 0.18:
            return "dress_short_or_fitted"
        return "dress"

    if fashion_summary["top_present"] and fashion_summary["pants_present"]:
        return "top_and_pants"

    if fashion_summary["top_present"] and fashion_summary["skirt_present"]:
        return "top_and_skirt"

    if fashion_summary["top_present"] and not fashion_summary["bottom_present"]:
        if legs_ratio > 0.18 and torso_ratio > 0.03:
            return "bodysuit_or_lingerie_like"
        return "top_only"

    if not fashion_summary["dress_present"] and not fashion_summary["bottom_present"] and torso_ratio > 0.05:
        return "very_revealing_or_underwear_like"

    return "unknown"


def calculate_structure_score(detected_labels, fashion_summary):
    labels_set = set(detected_labels)

    score = 0
    reasons = []

    if fashion_summary["top_present"]:
        score += 1
        reasons.append("Exista o piesa superioara.")

    if fashion_summary["bottom_present"]:
        score += 2
        reasons.append("Exista o piesa inferioara clara.")

    if fashion_summary["dress_present"]:
        score += 2
        reasons.append("Exista o rochie, deci outfitul are structura clara.")

    if fashion_summary["bag_present"]:
        score += 1
        reasons.append("Geanta adauga structura vizuala.")

    if "hat" in labels_set:
        score -= 1
        reasons.append("Palaria poate face look-ul mai putin office.")

    if not fashion_summary["bottom_present"] and not fashion_summary["dress_present"]:
        score -= 3
        reasons.append("Lipseste o piesa inferioara clara sau o rochie.")

    return score, reasons


def calculate_elegance_score(detected_labels, fashion_summary, color_score, exposure_level):
    score = 5
    reasons = []

    if color_score >= 8:
        score += 2
        reasons.append("Paleta cromatica este controlata si coerenta.")

    if fashion_summary["dress_present"]:
        score += 2
        reasons.append("Rochia ridica nivelul de eleganta in multe contexte.")

    if fashion_summary["pants_present"] and fashion_summary["top_present"]:
        score += 1
        reasons.append("Combinatia top + pants poate fi eleganta daca este bine executata.")

    if fashion_summary["bag_present"]:
        score += 1
        reasons.append("Geanta adauga structura si polish.")

    if fashion_summary["belt_present"]:
        score += 1
        reasons.append("Cureaua adauga definire si structura.")

    if fashion_summary["hat_present"]:
        score -= 1
        reasons.append("Palaria foarte statement poate reduce eleganta clasica.")

    if exposure_level == "moderate":
        score -= 1
        reasons.append("Expunerea moderata reduce putin impresia de eleganta clasica.")

    if exposure_level == "revealing":
        score -= 3
        reasons.append("Expunerea mare reduce serios eleganta pentru contexte clasice.")

    score = max(0, min(score, 10))

    if score >= 8:
        level = "elegant"
    elif score >= 5:
        level = "smart"
    else:
        level = "casual_or_bold"

    return score, level, reasons


def detect_style_vibe(detected_labels, fashion_summary, color_score, exposure_level, garment_type):
    vibe_scores = {
        "elegant": 0,
        "bold": 0,
        "relaxed": 0,
        "clean": 0,
        "dramatic": 0,
        "sexy": 0
    }

    reasons = []

    if color_score >= 8:
        vibe_scores["elegant"] += 2
        vibe_scores["clean"] += 2
        reasons.append("Paleta cromatica bine controlata sustine un vibe elegant/clean.")

    if fashion_summary["dress_present"]:
        vibe_scores["elegant"] += 2
        reasons.append("Rochia poate sustine un vibe elegant.")

    if fashion_summary["bag_present"]:
        vibe_scores["elegant"] += 1
        vibe_scores["clean"] += 1
        reasons.append("Geanta adauga structura si polish.")

    if fashion_summary["hat_present"]:
        vibe_scores["bold"] += 2
        vibe_scores["dramatic"] += 2
        reasons.append("Palaria statement impinge look-ul spre bold/dramatic.")

    if fashion_summary["jewelry_present"]:
        vibe_scores["bold"] += 1
        vibe_scores["dramatic"] += 1
        reasons.append("Accesoriile vizibile cresc expresivitatea.")

    if garment_type in {"top_and_pants", "top_and_skirt"} and exposure_level == "covered":
        vibe_scores["relaxed"] += 2
        reasons.append("Structura simpla si acoperita sustine un vibe relaxed.")

    if exposure_level == "moderate":
        vibe_scores["sexy"] += 2
        reasons.append("Expunerea moderata impinge look-ul spre sexy.")

    if exposure_level == "revealing":
        vibe_scores["sexy"] += 4
        vibe_scores["bold"] += 1
        reasons.append("Expunerea mare impinge look-ul clar spre sexy/bold.")

    if garment_type in {"bodysuit_or_lingerie_like", "very_revealing_or_underwear_like"}:
        vibe_scores["sexy"] += 4
        vibe_scores["bold"] += 2
        reasons.append("Tipul piesei sugereaza un look sexy/bold, nu clasic.")

    if fashion_summary["top_present"] and fashion_summary["bottom_present"] and exposure_level == "covered":
        vibe_scores["clean"] += 2
        reasons.append("Combinatia clara de piese sustine un vibe clean.")

    sorted_vibes = sorted(vibe_scores.items(), key=lambda x: x[1], reverse=True)
    primary_vibe = sorted_vibes[0][0]
    secondary_vibe = sorted_vibes[1][0]

    return {
        "primary_vibe": primary_vibe,
        "secondary_vibe": secondary_vibe,
        "vibe_scores": vibe_scores,
        "vibe_reasons": reasons
    }


def calculate_vibe_match(selected_occasion, primary_vibe):
    vibe_match_map = {
        "office": {"elegant", "clean"},
        "interview": {"elegant", "clean"},
        "university": {"relaxed", "clean", "bold"},
        "first_date": {"elegant", "clean", "sexy", "bold"},
        "party": {"bold", "dramatic", "sexy"},
        "dinner": {"elegant", "clean", "dramatic"}
    }

    allowed_vibes = vibe_match_map.get(selected_occasion, set())

    if primary_vibe in allowed_vibes:
        return {
            "vibe_match": True,
            "vibe_match_score": 9,
            "vibe_match_feedback": f"Vibe-ul detectat ({primary_vibe}) se potriveste bine cu ocazia {selected_occasion}."
        }

    return {
        "vibe_match": False,
        "vibe_match_score": 4,
        "vibe_match_feedback": f"Vibe-ul detectat ({primary_vibe}) nu este ideal pentru ocazia {selected_occasion}."
    }


def calculate_office_penalty(detected_labels, fashion_summary, exposure_level, exposure_details, garment_type):
    labels_set = set(detected_labels)

    penalty = 0
    reasons = []

    legs_ratio = exposure_details["legs_ratio"]
    torso_ratio = exposure_details["torso_ratio"]

    if not fashion_summary["bottom_present"] and not fashion_summary["dress_present"]:
        penalty += 4
        reasons.append("Outfitul nu are o piesa inferioara clara pentru office.")

    if exposure_level == "moderate":
        penalty += 2
        reasons.append("Gradul de expunere este cam mare pentru office.")

    if exposure_level == "revealing":
        penalty += 5
        reasons.append("Outfitul este prea revelator pentru office.")

    if legs_ratio > 0.18 and not fashion_summary["bottom_present"] and not fashion_summary["dress_present"]:
        penalty += 3
        reasons.append("Picioarele sunt foarte expuse fara acoperire suficienta pentru office.")

    if torso_ratio > 0.05 and not fashion_summary["dress_present"]:
        penalty += 2
        reasons.append("Zona torso este prea evidenta pentru un context office.")

    if "hat" in labels_set:
        penalty += 1
        reasons.append("Palaria accentueaza un styling prea fashion-costume pentru office.")

    if garment_type in {"bodysuit_or_lingerie_like", "very_revealing_or_underwear_like"}:
        penalty += 4
        reasons.append("Outfitul pare mai degraba body/lenjerie/costume look decat officewear.")

    return penalty, reasons


def calculate_occasion_score(
    occasion,
    detected_labels,
    color_score,
    exposure_level,
    fashion_summary,
    exposure_details,
    garment_type,
    elegance_level
):
    score = 5
    reasons = []
    labels_set = set(detected_labels)

    if occasion == "office":
        structure_score, structure_reasons = calculate_structure_score(
            detected_labels,
            fashion_summary
        )
        office_penalty, office_penalty_reasons = calculate_office_penalty(
            detected_labels,
            fashion_summary,
            exposure_level,
            exposure_details,
            garment_type
        )

        score += structure_score
        reasons.extend(structure_reasons)

        if color_score >= 8:
            score += 1
            reasons.append("Paleta cromatica este destul de echilibrata pentru office.")

        if elegance_level == "elegant":
            score += 1
            reasons.append("Nivelul de eleganta sustine contextul office.")

        score -= office_penalty
        reasons.extend(office_penalty_reasons)

        if garment_type in {"bodysuit_or_lingerie_like", "very_revealing_or_underwear_like"}:
            score = min(score, 2)

    elif occasion == "interview":
        if fashion_summary["top_present"] and (
            fashion_summary["bottom_present"] or fashion_summary["dress_present"]
        ):
            score += 2
            reasons.append("Outfitul are o structura mai apropiata de un context profesional.")

        if color_score >= 8:
            score += 1
            reasons.append("Culorile controlate ajuta la un look mai profesionist.")

        if elegance_level == "elegant":
            score += 1
            reasons.append("Nivelul de eleganta ajuta pentru interviu.")

        if exposure_level == "moderate":
            score -= 2
            reasons.append("Outfitul arata prea multa piele pentru un interviu.")

        if exposure_level == "revealing":
            score -= 5
            reasons.append("Outfitul este clar nepotrivit pentru un interviu.")

        if not fashion_summary["bottom_present"] and not fashion_summary["dress_present"]:
            score -= 3
            reasons.append("Lipseste o piesa inferioara sau o rochie adecvata pentru interviu.")

        if "hat" in labels_set:
            score -= 1
            reasons.append("Palaria reduce formalitatea pentru un interviu.")

        if garment_type in {"bodysuit_or_lingerie_like", "very_revealing_or_underwear_like"}:
            score = min(score, 2)

    elif occasion == "university":
        if fashion_summary["top_present"]:
            score += 2
            reasons.append("Outfitul pare potrivit pentru un context relaxat de zi cu zi.")

        if fashion_summary["bag_present"]:
            score += 1
            reasons.append("Accesoriile sunt practice pentru universitate.")

        if color_score >= 7:
            score += 1
            reasons.append("Culorile functioneaza bine pentru un look casual coerent.")

        if exposure_level == "revealing":
            score -= 2
            reasons.append("Outfitul este destul de revelator pentru un context de zi cu zi.")

    elif occasion == "first_date":
        if color_score >= 8:
            score += 2
            reasons.append("Culorile bine armonizate ajuta mult pentru prima impresie.")

        if fashion_summary["dress_present"] or (
            fashion_summary["top_present"] and fashion_summary["bottom_present"]
        ):
            score += 1
            reasons.append("Combinatia vestimentara este suficient de clara si intentionata.")

        if fashion_summary["bag_present"]:
            score += 1
            reasons.append("Accesoriul adauga un plus de stil.")

        if elegance_level in {"smart", "elegant"}:
            score += 1
            reasons.append("Outfitul are o energie destul de bine construita pentru first date.")

        if garment_type == "bodysuit_or_lingerie_like":
            score -= 2
            reasons.append("Look-ul pare prea apropiat de lenjerie/body pentru majoritatea first date-urilor.")

    elif occasion == "party":
        if fashion_summary["dress_present"]:
            score += 2
            reasons.append("Rochia se potriveste bine pentru party.")

        if fashion_summary["jewelry_present"] or fashion_summary["bag_present"]:
            score += 1
            reasons.append("Accesoriile sustin mai bine contextul de party.")

        if color_score >= 7:
            score += 1
            reasons.append("Paleta cromatica este suficient de atractiva.")

        if exposure_level == "revealing":
            score += 1
            reasons.append("Look-ul mai indraznet poate functiona pentru party.")

        if garment_type in {"bodysuit_or_lingerie_like", "very_revealing_or_underwear_like"}:
            score += 1
            reasons.append("Aspectul mai costume/bold poate merge intr-un context de party sau show look.")

    elif occasion == "dinner":
        if color_score >= 8:
            score += 2
            reasons.append("Culorile armonioase merg bine pentru dinner.")

        if fashion_summary["dress_present"] or fashion_summary["bag_present"]:
            score += 1
            reasons.append("Outfitul are elemente care il fac mai bine construit vizual.")

        if elegance_level in {"smart", "elegant"}:
            score += 1
            reasons.append("Nivelul de eleganta ajuta pentru dinner.")

        if exposure_level == "revealing":
            score -= 1
            reasons.append("Pentru un dinner, outfitul poate parea prea revelator.")

    score = max(0, min(score, 10))
    return score, reasons


def generate_occasion_feedback(occasion, occasion_score):
    if occasion_score >= 8:
        return f"Outfitul este foarte potrivit pentru {occasion} 🔥"
    elif occasion_score >= 5:
        return f"Outfitul merge decent pentru {occasion}, dar poate fi imbunatatit."
    else:
        return f"Outfitul nu este foarte potrivit pentru {occasion}."


def apply_database_rules(predicted_top_item, occasion):
    if not predicted_top_item:
        return 0, ["Nu exista o piesa superioara prezisa din baza de date."]

    bonus = 0
    reasons = []

    recommended_occasions = predicted_top_item.get("recommended_occasions", [])
    elegance_score = int(predicted_top_item.get("elegance_score", 0))
    coverage_level = predicted_top_item.get("coverage_level", "")
    subcategory = predicted_top_item.get("subcategory", "")

    if occasion in recommended_occasions:
        bonus += 2
        reasons.append(f"Piesa '{subcategory}' este recomandata pentru ocazia {occasion}.")
    else:
        bonus -= 2
        reasons.append(f"Piesa '{subcategory}' nu este recomandata pentru ocazia {occasion}.")

    if occasion in ["office", "interview"]:
        if elegance_score >= 8:
            bonus += 2
            reasons.append("Scorul mare de eleganta ajuta pentru un context profesional.")

        if coverage_level == "revealing":
            bonus -= 3
            reasons.append("Nivelul de acoperire este prea mic pentru un context profesional.")

        if subcategory in ["bra"]:
            bonus -= 5
            reasons.append("Un bra nu este potrivit pentru office sau interview.")

        if subcategory in ["shirt", "blouse", "blazer"]:
            bonus += 2
            reasons.append(f"{subcategory.capitalize()} este o alegere buna pentru office/interview.")

    if occasion == "party":
        if subcategory in ["bra", "bodysuit", "dress"]:
            bonus += 2
            reasons.append(f"{subcategory.capitalize()} poate functiona bine pentru party.")

    if occasion == "first_date":
        if subcategory in ["bodysuit", "dress", "blouse"]:
            bonus += 1
            reasons.append(f"{subcategory.capitalize()} poate merge pentru first date, in functie de styling.")

    return bonus, reasons


def rank_occasions(
    detected_labels,
    color_score,
    exposure_level,
    fashion_summary,
    exposure_details,
    garment_type,
    elegance_level
):
    occasions = ["office", "interview", "university", "first_date", "party", "dinner"]
    scores = {}

    for occ in occasions:
        occ_score, _ = calculate_occasion_score(
            occ,
            detected_labels,
            color_score,
            exposure_level,
            fashion_summary,
            exposure_details,
            garment_type,
            elegance_level
        )
        scores[occ] = occ_score

    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    best_occasions = sorted_items[:3]
    worst_occasions = sorted_items[-2:]

    return scores, best_occasions, worst_occasions


@app.post("/upload")
def upload_image(
    occasion: str = Form(...),
    file: UploadFile = File(...)
):
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    colors = extract_colors(file_path)
    color_score = calculate_color_score(colors)
    color_feedback = generate_color_feedback(color_score)

    segmentation, detected_labels = parse_fashion_items(file_path)
    fashion_summary = build_fashion_summary(detected_labels)
    annotated_path = save_segmentation_overlay(file_path, segmentation)

    exposure_score, exposure_level, exposure_reasons, exposure_details = calculate_body_exposure(segmentation)

    top_prediction = infer_top_type(fashion_summary, exposure_level)
    db_bonus, db_reasons = apply_database_rules(top_prediction, occasion)

    garment_type = estimate_garment_type(
        detected_labels,
        fashion_summary,
        exposure_details
    )

    elegance_score, elegance_level, elegance_reasons = calculate_elegance_score(
        detected_labels,
        fashion_summary,
        color_score,
        exposure_level
    )

    vibe_result = detect_style_vibe(
        detected_labels,
        fashion_summary,
        color_score,
        exposure_level,
        garment_type
    )

    vibe_match_result = calculate_vibe_match(
        occasion,
        vibe_result["primary_vibe"]
    )

    occasion_score, occasion_reasons = calculate_occasion_score(
        occasion,
        detected_labels,
        color_score,
        exposure_level,
        fashion_summary,
        exposure_details,
        garment_type,
        elegance_level
    )

    occasion_score = max(0, min(10, occasion_score + db_bonus))
    occasion_reasons.extend(db_reasons)

    occasion_feedback = generate_occasion_feedback(occasion, occasion_score)

    occasion_scores, best_occasions, worst_occasions = rank_occasions(
        detected_labels,
        color_score,
        exposure_level,
        fashion_summary,
        exposure_details,
        garment_type,
        elegance_level
    )

    return {
        "filename": file.filename,
        "occasion": occasion,
        "colors": colors,
        "color_score": color_score,
        "color_feedback": color_feedback,
        "detected_fashion_labels": detected_labels,
        "fashion_summary": fashion_summary,
        "predicted_top_item": top_prediction,
        "database_bonus": db_bonus,
        "database_reasons": db_reasons,
        "estimated_garment_type": garment_type,
        "elegance_score": elegance_score,
        "elegance_level": elegance_level,
        "elegance_reasons": elegance_reasons,
        "style_vibe": vibe_result,
        "vibe_match": vibe_match_result,
        "exposure_score": exposure_score,
        "exposure_level": exposure_level,
        "exposure_reasons": exposure_reasons,
        "exposure_details": exposure_details,
        "occasion_score": occasion_score,
        "occasion_feedback": occasion_feedback,
        "occasion_reasons": occasion_reasons,
        "occasion_scores_all": occasion_scores,
        "best_occasions": best_occasions,
        "worst_occasions": worst_occasions,
        "annotated_image_url": f"/annotated/{os.path.basename(annotated_path)}"
    }