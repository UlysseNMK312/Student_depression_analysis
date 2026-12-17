"""
    Feature engineering file

    - feature creation
    - feature selection
    - feature extraction

"""

# ================ Importation des bibliotheques ========================

import os
import pandas as pd
import numpy as np


# ================ Importation des donnees =======================
try :
    data = pd.read_csv(r'D:\Documents\self learning\ML\Student Depression\Student_depression_analysis\data\processed\final_clean_student_depression_dataset.csv')
    print(data.head())

except FileNotFoundError:
    print("Fichier non trouve!")

def create_variable(data):
    """
    Cree des nouvelles variables a partir de celles existantes

    """

    df =  data.copy()

    # Ration etude / travail et sommeil

    # if "work/study_hours" in df.columns and "sleep_duration" :
    #     df["ratio_study_sleep"] = (
    #         df['work/study_hours'] / (df['sleep_duration'])
    #     )

    # # Probleme de sommeil
    # if "sleep_duration" in df.columns:
    #     df["low_sleep_duration"] = (df["sleep_duration"] < 6).astype(int)

    # surcharge d'etude
    if "work/study_hours" in data.columns:
        df["surcharge_etude"] = (df["work/study_hours"] > 8).astype(int)

    # performance academique faible
    if "cgpa" in df.columns:
        df["low_cgpa"] = (df['cgpa'] < df['cgpa'].quantile(0.25)).astype(int)

    # niveau de stress financier eleve
    if "financial_stress" in df.columns:
        df['high_financial_stress'] = (df['financial_stress'] >= df['financial_stress'].quantile(0.75)).astype(int)

    # categorie d'age
    if "age" in df.columns:
        df["age_group"] = pd.cut(
            df["age"], 
            bins=[18, 20, 30, 40, 50],
            labels=["19-23", "24-26", "27-29", "Plus de 30"]
        )

    # Pression academique
    if "academic_pressure" in df.columns:
        df['high_academic_pressure'] = (df['academic_pressure'] >= df['academic_pressure'].quantile(0.75)).astype(int)

    # satisfaction academique elevee
    if "study_satisfaction" in df.columns:
        df["high_study_satisfaction"] = (df["study_satisfaction"] >= df["study_satisfaction"].quantile(0.75)).astype(int)

    print("\n Nouvelles variables creees : ")

    new_features = [
        "ratio_study_sleep",
        "low_sleep_duration",
        "surcharge_etude",
        "low_cgpa",
        "high_financial_stress",
        "age_group",
        "high_academic_pressure",
        "high_study_satisfaction"

    ]

    for var in new_features:
        if var in df.columns:
            print(var)

    return df


df = create_variable(data)

print(df)


