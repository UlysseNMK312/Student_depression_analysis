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
    X_test  = pd.read_csv(r'D:\Documents\self learning\ML\Student Depression\Student_depression_analysis\data\processed\x_test.csv')
    y_train = pd.read_csv(r'D:\Documents\self learning\ML\Student Depression\Student_depression_analysis\data\processed\y_train.csv')
    y_test  = pd.read_csv(r'D:\Documents\self learning\ML\Student Depression\Student_depression_analysis\data\processed\y_test.csv')
    print(X_train.dtypes.count())
    print(X_test.dtypes.count())
    print(y_train.dtypes.count())
    print(y_test.dtypes.count())

except FileNotFoundError:
    print("File not found")

# creation du modele

lr = LinearRegression()
lr.fit(X_train, y_train)

print("Score : ", lr.score(X_test, y_test))





