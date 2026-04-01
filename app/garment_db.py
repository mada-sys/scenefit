import csv
import os

GARMENTS_CSV = "wardrobe_db/garments.csv"


def load_garment_database():
    garments = []

    if not os.path.exists(GARMENTS_CSV):
        return garments

    with open(GARMENTS_CSV, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            row["elegance_score"] = int(row["elegance_score"])
            row["recommended_occasions"] = row["recommended_occasions"].split("|")
            garments.append(row)

    return garments

def find_garments_by_subcategory(subcategory):
    garments = load_garment_database()
    results = []

    for garment in garments:
        if garment["subcategory"].lower() == subcategory.lower():
            results.append(garment)

    return results

def get_all_subcategories():
    garments = load_garment_database()
    subcategories = set()

    for g in garments:
        subcategories.add(g["subcategory"])

    return list(subcategories)