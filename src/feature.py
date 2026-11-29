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
    data = pd.read_csv(r'D:\Documents\self learning\ML\Student Depression\Student_depression_analysis\data\processed\clean_student_depression_dataset.csv')
    print(data.head())

except FileNotFoundError:
    print("Fichier non trouve!")



