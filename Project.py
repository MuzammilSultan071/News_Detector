import zipfile as zf #this is a module by which we can read write or append extract to zip file
import os

with zf.ZipFile("archive.zip","r") as ref_zip:# here we just use data to training or testing something but no need write anything so it is now in read mode
    ref_zip.extractall() #as we know zip file compresses data here we are extracting to use
os.listdir() #this is just to list out contents

import pandas as pd
import torch
fake=pd.read_csv("Fake.csv")
true=pd.read_csv("True.csv")
# this function basically reads text in csv file and loads into a dataframe

#print("fake news",fake.head())
#print("true news",true.head()) .head() give first 5 rows just to know what it is
fake['label']=0
true['label']=1
#we are going to shuffle true and fake news do we are labelling them

fake=fake[['title','label']]
true=true[['title','label']]

data=pd.concat([fake,true],axis=0)
data=data.sample(frac=1).reset_index(drop=True)# frac=1 is for..we are shuffling whole data and reset index is to give index after shuffling
#data.head()

#print(data.isnull().sum())-> just to check is there anything missing (None)
print(data['label'].value_counts()) #this is like if there are three different types of characters or something it counts how many of them have first type character

data['title']=data['title'].str.lower() #if we dont normalize they will considered as two other token but we know language data=DATA

data['title']=data['title'].str.replace(r"[^a-zA-Z\s]","",regex=True)
#this replaces anything otherthan alphabets and space with just"", we are using r" so that it won't treart as escape characters

import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')
stop_words=set(stopwords.words('english'))

data['title']=data['title'].apply(lambda x: ' '.join([word for word in x.split() if word.lower() not in stop_words]))
#just removing stop words from titles
data['title']=data['title'].str.split()
data.head()

from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer=TfidfVectorizer()
data['title'] = data['title'].apply(lambda x: ' '.join(x) if isinstance(x, list) else x)
#this checks that everything is a single text string
tfidf_matrix=vectorizer.fit_transform(data['title'])
#main work here changing text to matrix of num
type(tfidf_matrix)

x=tfidf_matrix.toarray()
#print(x)
#x.shape
y=data['label']
y=y.values# basically we want in tensors so first converting into numpy array

import torch
import torch.nn as nn
import torch.nn.functional as fun
from sklearn.model_selection import train_test_split

data_small = data.sample(frac=0.2, random_state=42)#here data set is large so if I ran without taking some portion of data, it goes out of ram
tfidf_small = vectorizer.fit_transform(data_small['title']) #vectorizing I mean converting text into numerical vector  

x = tfidf_small.toarray()
y = data_small['label'].values #here we are converting panda series of labels to numpyarray 

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.1, random_state=42)
#splitting training testing and validatig sets 
x_train = torch.tensor(x_train, dtype=torch.float32)
x_val = torch.tensor(x_val, dtype=torch.float32)
x_test = torch.tensor(x_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)
#changing them into tensor because to apply pytorch functions 
input_size = tfidf_small.shape[1]

class news_detector(nn.Module):
    def __init__(self, input_size):
        super(news_detector, self).__init__()
        self.l1 = nn.Linear(input_size, 128)
        self.dropout = nn.Dropout(0.3)
        self.l2 = nn.Linear(128, 1)
 
    def forward(self, x):
        x = fun.relu(self.l1(x))
        x = self.dropout(x)
        x = fun.sigmoid(self.l2(x))
        return x

model = news_detector(input_size)#creating an object of name model 
bce = nn.BCELoss()
#bce is to check how close the prediction is to correct answer
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
#basically optimizer here is to upgrade weights by help of some learning rates
num_epochs = 50 # this number tells how many times we are training on dataset

for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()

    outputs = model(x_train).squeeze()
    loss_train = bce(outputs, y_train)

    loss_train.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_outputs = model(x_val).squeeze()
        val_loss = bce(val_outputs, y_val)

        val_preds = (val_outputs > 0.5).float()
        val_accuracy = (val_preds == y_val).sum().item() / len(y_val)

    print("Epoch:", epoch+1,"---Train Loss:", round(loss_train.item(), 4),"---Val Loss:", round(val_loss.item(), 4),"---Val Acc:", round(val_accuracy, 4))

model.eval()
with torch.no_grad():
    preds = (model(x_test).squeeze() > 0.5).float()
    test_acc = (preds == y_test).sum().item() / len(y_test)
print("\nFinal Test Accuracy:", round(test_acc, 4))

#basically this cell is for testing 
headline=input("text a headline:")
headline_vec=vectorizer.transform([headline])
import torch
headline_tensor= torch.tensor(headline_vec.toarray(),dtype=torch.float32)
#here we are converting tfidf vector to numpy array and to pytorch tensor
model.eval()
with torch.no_grad():
    output=model(headline_tensor)#for forward pass
    prob=torch.sigmoid(output).item()# this is to predict probability

if prob>0.5:
    print("fake news")
else:
    print("true news")

first_layer_weights = model.l1.weight.detach().cpu().numpy()
#here detach creates another tensor array without tracked by computation graph 
#and .cpu moves this memory to cpu because on gpu we will get error while converting it into numpy array
avg_word_weight = abs(first_layer_weights).mean(axis=0)


headline_tfidf = headline_vec.toarray()[0]#converts vector to array
contributions = headline_tfidf * avg_word_weight

feature_names = vectorizer.get_feature_names_out()
word_scores = list(zip(feature_names, contributions))
sorted_words = sorted(word_scores, key=lambda x: x[1], reverse=True)
print("\nTop words influencing this prediction:")
for word, score in sorted_words[:10]:
    print(f"{word}: {score:.4f}")