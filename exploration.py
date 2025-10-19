from collections import defaultdict
import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import os
import seaborn as sns
import matplotlib.pyplot as plt

# Download latest version
path = kagglehub.dataset_download("ajaypalsinghlo/world-happiness-report-2021")
print(path)

df = pd.read_csv(path+"/world-happiness-report-2021.csv")

# read in .txt as dictionary
countriesInWorld = defaultdict(int)
file = open("countriesOfWorld.txt","r")
for line in file:
    country = line.split("\t")[0]
    countriesInWorld[country] +=1
# We make them both sets
countries_from_file = set(countriesInWorld.keys())   
countries_from_df = set(df["Country name"])         
# perform two ops
missing_in_df = countries_from_file - countries_from_df
missing_in_file = countries_from_df - countries_from_file
#print("Missing in df:", missing_in_df)
#print("Missing in file:", missing_in_file)
#plt.figure(figsize=(8,4))
#sns.histplot(df['Ladder score'], bins=15, kde=True)
#plt.title('Distribution of Happiness Scores')
#plt.show()
print(df[['Country name', 'Ladder score']].sort_values('Ladder score', ascending=False).head(10))
print(df[['Country name', 'Ladder score']].sort_values('Ladder score').head(10))
#sns.pairplot(df[['Ladder score','Logged GDP per capita','Social support','Healthy life expectancy']])
#plt.title('Ladder Scores with features')
#plt.show()
target = "Ladder score"
print(df[target].describe())
