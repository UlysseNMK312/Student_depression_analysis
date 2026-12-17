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
    print(X_train.shape)
    print(X_test.shape)
    print(y_train.shape)
    print(y_test.shape)

except FileNotFoundError:
    print("File not found")


# print("Colonnes de X_train :", X_train.columns.tolist())
# print("Colonnes de X_test :", X_test.columns.tolist())

# # assert "depression" not in X_train.columns
# # assert "id" not in X_train.columns
# # assert "depression" not in X_test.columns
# # assert "id" not in X_test.columns

# # assert list(X_train.columns) == list(X_test.columns)

X_test =  X_test.drop(['id', 'depression'], axis=1)

# creation du modele

lr = LinearRegression()
lr.fit(X_train, y_train)
lr.predict(X_test)

print("Score : ", lr.score(X_test, y_test))





