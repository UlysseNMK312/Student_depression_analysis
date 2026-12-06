################################################
# importation des bibliotheques

import os
import numpy as np
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Importation du jeu de donnees

try :
    X_train = pd.read_csv(r'D:\Documents\self learning\ML\Student Depression\Student_depression_analysis\data\processed\x_train.csv')
    x_test  = pd.read_csv(r'D:\Documents\self learning\ML\Student Depression\Student_depression_analysis\data\processed\x_train.csv')
    print(X_train.head())
    print(x_test)

except FileNotFoundError:
    print("File not found")

