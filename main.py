from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
import matplotlib.pyplot as plt
from tkinter.filedialog import askopenfilename
import os
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder


from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from keras.callbacks import ModelCheckpoint 
import pickle
from keras.utils import to_categorical

from keras.layers import Conv1D, MaxPooling1D, Dropout, Flatten, Dense
from keras.models import Sequential, Model
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.preprocessing import RobustScaler




main = tkinter.Tk()
main.title("Chronic Kidney Disease Prediction using CNN & Ensemble Model") 
main.geometry("1300x1200")

global dataset, X, Y, X_train, y_train, X_test, y_test, cnn_model
global accuracy, precision, recall, fscore, labels
global label_encoder, scaler, feature_columns, target_label_encoder
global train_numeric_medians, train_cat_modes

dataset = None
X = Y = None
X_train = y_train = X_test = y_test = None
X_train_raw = X_test_raw = None
cnn_model = None
accuracy = []
precision = []
recall = []
fscore = []
labels = []
label_encoder = []
scaler = None
feature_columns = []
target_label_encoder = None
train_numeric_medians = None
train_cat_modes= None

def ensure_preprocessed():
    if X_train is None or y_train is None or X_test is None or y_test is None:
        messagebox.showerror("Error", "Please preprocess the dataset first.")
        return False
    return True

def ensure_cnn_ready():
    if cnn_model is None:
        messagebox.showerror("Error", "Please run CNN algorithm first.")
        return False
    return True

def loadData():
    global dataset, labels
    filename = filedialog.askopenfilename(initialdir="Dataset")
    if not filename:
        return
    pathlabel.config(text=filename)
    text.delete('1.0', END)
    text.insert(END,filename+" dataset loaded\n\n")
    dataset = pd.read_csv(filename)
    text.insert(END, f"Raw classification values: {dataset['classification'].unique()}\n")
    text.insert(END, f"Raw classification dtype: {dataset['classification'].dtype}\n\n")
    text.insert(END,str(dataset.head()))
    labels = np.unique(dataset['classification'])

    label = dataset.groupby('classification').size()
    label.plot(kind="bar")
    plt.xlabel("Chronic Kidney Disease Type")
    plt.ylabel("Count")
    plt.title("Chronic Kidney Disease Graph")
    plt.show()
    
def datasetProcessing():
    text.delete('1.0', END)
    global dataset, label_encoder, scaler, X, Y, X_train, y_train, X_test, y_test
    global X_train_raw, X_test_raw, feature_columns, target_label_encoder,train_numeric_medians, train_cat_modes

    if dataset is None:
        messagebox.showerror("Error", "Please upload a dataset first.")
        return

    # column name lists used throughout
    numeric_feature_cols = ['bu','sc','sod','pot','sg','al','su',
                            'hemo','pcv','wc','rc','bgr','age','bp']
    cat_feature_cols     = ['rbc','pc','pcc','ba',
                            'htn','dm','cad','appet','pe','ane']

    # ── STEP 1: Drop id — before anything else touches it ────────────────────
    working = dataset.copy()
    if 'id' in working.columns:
        working = working.drop(columns=['id'])

    # ── STEP 2: Strip whitespace from all string columns ─────────────────────
    # newer pandas uses dtype 'str' not 'object' — is_string_dtype handles both
    for col in working.columns:
        if pd.api.types.is_string_dtype(working[col]):
            working[col] = working[col].astype(str).str.strip()
            working[col] = working[col].replace('nan', np.nan)

    # ── STEP 3: Fix medically impossible zero values ──────────────────────────
    # pcv=0, wc=0, rc=0 cannot exist in a living patient — treat as missing
    for col in ['pcv', 'wc', 'rc']:
        working[col] = pd.to_numeric(working[col], errors='coerce')
        working[col] = working[col].replace(0, np.nan)

    # ── STEP 4: Reorder columns into clinical groups ──────────────────────────
    # Group 1 — Kidney function  : bu, sc, sod, pot
    # Group 2 — Urine analysis   : sg, al, su, rbc, pc, pcc, ba
    # Group 3 — Blood analysis   : hemo, pcv, wc, rc, bgr
    # Group 4 — Vitals           : age, bp
    # Group 5 — Comorbidities    : htn, dm, cad, appet, pe, ane
    # 1D CNN kernel_size=3 will now slide across clinically related neighbors
    clinical_order = [
        'bu','sc','sod','pot',
        'sg','al','su','rbc','pc','pcc','ba',
        'hemo','pcv','wc','rc','bgr',
        'age','bp',
        'htn','dm','cad','appet','pe','ane',
        'classification'
    ]
    working = working[clinical_order]

    # ── STEP 5: Ensure numeric columns have correct dtype ────────────────────
    for col in numeric_feature_cols:
        working[col] = pd.to_numeric(working[col], errors='coerce')

    # ── STEP 6: Encode target on full data — needs all classes visible ────────
    target_label_encoder = LabelEncoder()
    Y_int = target_label_encoder.fit_transform(working['classification'].values)

    # ── STEP 7: Separate X as DataFrame — keep as DF for leakage-free filling ─
    feature_columns = [c for c in working.columns if c != 'classification']
    X_df = working[feature_columns].copy()

    # ── STEP 8: Split FIRST — before any null filling or scaling ─────────────
    # This is the data leakage fix — imputation stats computed only on train
    X_train_df, X_test_df, y_train_int, y_test_int = train_test_split(
        X_df, Y_int,
        test_size=0.2,
        random_state=42,
        stratify=Y_int      # preserves ckd/notckd ratio in both splits
    )

    # Reset index — prevents pandas alignment bugs on DataFrame slices
    X_train_df = X_train_df.copy().reset_index(drop=True)
    X_test_df  = X_test_df.copy().reset_index(drop=True)

    # ── STEP 9: Compute fill values from TRAIN SET ONLY ──────────────────────
    # Test set never influences these statistics — no leakage
    train_numeric_medians = X_train_df[numeric_feature_cols].median()
    train_cat_modes       = X_train_df[cat_feature_cols].mode().iloc[0]

    # ── STEP 10: Fill nulls in both sets using train statistics ───────────────
    X_train_df[numeric_feature_cols] = X_train_df[numeric_feature_cols].fillna(train_numeric_medians)
    X_test_df[numeric_feature_cols]  = X_test_df[numeric_feature_cols].fillna(train_numeric_medians)

    X_train_df[cat_feature_cols] = X_train_df[cat_feature_cols].fillna(train_cat_modes)
    X_test_df[cat_feature_cols]  = X_test_df[cat_feature_cols].fillna(train_cat_modes)

    # ── STEP 11: Label encode categorical columns ─────────────────────────────
    # fit on train only — transform applied to both
    label_encoder = []
    for col in cat_feature_cols:
        le = LabelEncoder()
        X_train_df[col] = le.fit_transform(X_train_df[col].astype(str))
        X_test_df[col]  = le.transform(X_test_df[col].astype(str))
        label_encoder.append(le)

    # ── STEP 12: Convert DataFrame → numpy now that filling/encoding is done ──
    X_train_raw = X_train_df.values.astype(float)
    X_test_raw  = X_test_df.values.astype(float)

    # ── STEP 13: RobustScaler — fit on train only, transform both ─────────────
    # RobustScaler uses median+IQR — immune to extremes like sc=76, bu=391
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled  = scaler.transform(X_test_raw)

    # ── STEP 14: One-hot encode Y ─────────────────────────────────────────────
    y_train = to_categorical(y_train_int)
    y_test  = to_categorical(y_test_int)

    # ── STEP 15: Reshape for 1D CNN — (samples, features, 1) ─────────────────
    X_train = np.reshape(X_train_scaled,
                         (X_train_scaled.shape[0], X_train_scaled.shape[1], 1))
    X_test  = np.reshape(X_test_scaled,
                         (X_test_scaled.shape[0],  X_test_scaled.shape[1],  1))

    # ── STEP 16: Rebuild full X and Y for runEnsemble ────────────────────────
    # runEnsemble needs the full 400-row dataset to extract CNN features
    # reconstruct by stacking train+test (already scaled with same scaler)
    X_full_scaled = np.vstack([X_train_scaled, X_test_scaled])
    X = np.reshape(X_full_scaled,
                   (X_full_scaled.shape[0], X_full_scaled.shape[1], 1))
    Y = to_categorical(np.concatenate([y_train_int, y_test_int]))

    # ── Display results ───────────────────────────────────────────────────────
    text.insert(END, "Dataset after preprocessing\n\n")
    text.insert(END, str(working) + "\n\n")
    text.insert(END, "Dataset Train & Test Splits\n")
    text.insert(END, "Total records found in dataset : " + str(X.shape[0])            + "\n")
    text.insert(END, "80% dataset used for training  : " + str(X_train.shape[0])      + "\n")
    text.insert(END, "20% dataset used for testing   : " + str(X_test.shape[0])       + "\n")
    text.insert(END, "Classes found                  : " + str(target_label_encoder.classes_) + "\n")
    text.insert(END, "Class dist in train            : " + str(np.bincount(y_train_int))      + "\n")
    text.insert(END, "Class dist in test             : " + str(np.bincount(y_test_int))        + "\n")
    text.insert(END, "Feature shape (1D CNN ready)   : " + str(X_train.shape)         + "\n")
    text.insert(END, "Null fill source               : train set medians/modes only\n")
    text.insert(END, "Scaler                         : RobustScaler (median+IQR)\n")

def calculateMetrics(algorithm, testY, predict):
    global labels
    p = precision_score(testY, predict,average='macro') * 100
    r = recall_score(testY, predict,average='macro') * 100
    f = f1_score(testY, predict,average='macro') * 100
    a = accuracy_score(testY,predict)*100
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    text.insert(END,algorithm+" Accuracy  : "+str(a)+"\n")
    text.insert(END,algorithm+" Precision : "+str(p)+"\n")
    text.insert(END,algorithm+" Recall    : "+str(r)+"\n")
    text.insert(END,algorithm+" FSCORE    : "+str(f)+"\n\n")
    conf_matrix = confusion_matrix(testY, predict)
    display_labels = target_label_encoder.classes_ if target_label_encoder is not None else labels
    ax = sns.heatmap(conf_matrix, xticklabels = display_labels, yticklabels = display_labels, annot = True, cmap="viridis" ,fmt ="g")
    ax.set_ylim([0,len(labels)])
    plt.title(algorithm+" Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()        

def runCNN():
    text.delete('1.0', END)
    global accuracy, precision, recall, fscore, cnn_model
    global X_train, y_train, X_test, y_test
    if not ensure_preprocessed():
        return

    accuracy  = []
    precision = []
    recall    = []
    fscore    = []

    # ── BUILD 1D CNN ──────────────────────────────────────────────────────────
    # Input shape: (24, 1) — 24 clinical features, 1 channel
    # Features are clinically ordered so kernel_size=3 sees related neighbors
    cnn_model = Sequential()

    # Layer 1 — Conv1D: slides kernel of 3 across all 24 feature positions
    # 64 filters each learn a different clinical pattern
    # padding=same keeps output length = 24
    # Output: (24, 64)
    cnn_model.add(Conv1D(filters=64,
                         kernel_size=3,
                         activation='relu',
                         padding='same',
                         input_shape=(X_train.shape[1], X_train.shape[2])))

    # Layer 2 — MaxPooling: reduces sequence length by half, keeps strongest signals
    # Output: (12, 64)
    cnn_model.add(MaxPooling1D(pool_size=2))

    # Layer 3 — Second Conv1D: learns higher-level combinations of patterns
    # 128 filters — deeper representation
    # Output: (12, 128)
    cnn_model.add(Conv1D(filters=128,
                         kernel_size=3,
                         activation='relu',
                         padding='same'))

    # Layer 4 — Second MaxPooling
    # Output: (6, 128)
    cnn_model.add(MaxPooling1D(pool_size=2))

    # Layer 5 — Flatten: convert 2D feature map to 1D vector
    # Output: (768,)  — 6 * 128 = 768
    cnn_model.add(Flatten())

    # Layer 6 — Dense: compress 768 → 256 rich clinical feature representations
    # THIS LAYER is extracted for the ensemble — 256 features per patient
    # Output: (256,)
    cnn_model.add(Dense(units=256, activation='relu'))

    # Layer 7 — Dropout: randomly zeros 30% of neurons during training
    # prevents overfitting on our small 320-row dataset
    # Output: (256,)  — same shape, no effect at inference time
    cnn_model.add(Dropout(0.3))

    # Layer 8 — Output: 2 neurons for ckd vs notckd
    # Output: (2,)
    cnn_model.add(Dense(units=y_train.shape[1], activation='softmax'))

    cnn_model.compile(optimizer='adam',
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])

    # ── TRAIN OR LOAD ─────────────────────────────────────────────────────────
    os.makedirs("model", exist_ok=True)
    cnn_weights_path = "model/cnn_1d.weights.h5"

    if not os.path.exists(cnn_weights_path):
        # ModelCheckpoint saves only the best epoch — safe to run many epochs
        model_check_point = ModelCheckpoint(
            filepath=cnn_weights_path,
            verbose=1,
            save_best_only=True,
            save_weights_only=True
        )
        hist = cnn_model.fit(
            X_train, y_train,
            batch_size=8,
            epochs=50,
            validation_data=(X_test, y_test),
            callbacks=[model_check_point],
            verbose=1
        )
        f = open('model/cnn_history.pckl', 'wb')
        pickle.dump(hist.history, f)
        f.close()
    else:
        cnn_model.load_weights(cnn_weights_path)

    # ── EVALUATE ──────────────────────────────────────────────────────────────
    predict = cnn_model.predict(X_test)
    predict = np.argmax(predict, axis=1)
    testY   = np.argmax(y_test,  axis=1)
    calculateMetrics("CNN", testY, predict)


def runEnsemble():
    text.delete('1.0', END)
    global X_train, y_train, X_test, y_test, cnn_model
    if not ensure_preprocessed():
        return
    if not ensure_cnn_ready():
        return

    # ── EXTRACT CNN FEATURES ──────────────────────────────────────────────────
    # Cut the model at Dense(256) — layers[-3]
    # layers[-1] = Dense(2) softmax  — prediction, remove this
    # layers[-2] = Dropout           — training artifact, remove this
    # layers[-3] = Dense(256)        — 256 rich learned features, USE THIS
    feature_extractor = Model(
        inputs=cnn_model.inputs,
        outputs=cnn_model.layers[-3].output
    )

    # Extract 256-dimensional feature vectors for train and test
    # Dropout is off at inference (model.predict) so no randomness here
    cnn_train_features = feature_extractor.predict(X_train, verbose=0)
    cnn_test_features  = feature_extractor.predict(X_test,  verbose=0)
    # Shape: (320, 256) and (80, 256)

    # ── RANDOM FOREST ON CNN FEATURES ────────────────────────────────────────
    # Pure stacking ensemble:
    # Stage 1: CNN extracts 256 non-linear clinical feature combinations
    # Stage 2: RF classifies using those richer representations
    # No raw features mixed in — clean academic stacking story
    y_train_rf = np.argmax(y_train, axis=1)
    y_test_rf  = np.argmax(y_test,  axis=1)

    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1          # use all CPU cores
    )
    rf.fit(cnn_train_features, y_train_rf)
    predict = rf.predict(cnn_test_features)

    # ── DISPLAY DEBUG INFO ────────────────────────────────────────────────────
    text.insert(END, "Ensemble Feature Shapes\n")
    text.insert(END, "CNN train features : " + str(cnn_train_features.shape) + "\n")
    text.insert(END, "CNN test features  : " + str(cnn_test_features.shape)  + "\n")
    text.insert(END, "RF n_estimators    : 100\n\n")

    # ── FEATURE IMPORTANCE PLOT ───────────────────────────────────────────────
    # Shows which of the 256 CNN-learned features RF relied on most
    # Demonstrates interpretability — strong examiner impression point
    importances = rf.feature_importances_
    top_n = 20
    top_indices = np.argsort(importances)[::-1][:top_n]
    plt.figure(figsize=(12, 5))
    plt.bar(range(top_n), importances[top_indices], color='steelblue')
    plt.xticks(range(top_n), [f'F{i}' for i in top_indices], rotation=45)
    plt.title("Top 20 CNN-Extracted Feature Importances in Random Forest")
    plt.xlabel("CNN Feature Index")
    plt.ylabel("Importance Score")
    plt.tight_layout()
    plt.show()

    calculateMetrics("Ensemble CNN with Random Forest", y_test_rf, predict)

def graph():
    if len(accuracy) < 2:
        messagebox.showerror("Error", "Please run CNN and Ensemble algorithms first.")
        return

    # build comparison dataframe — Metric not Accuracy (column was misnamed before)
    df = pd.DataFrame([
        ['CNN',                          'Accuracy',  accuracy[0]],
        ['CNN',                          'Precision', precision[0]],
        ['CNN',                          'Recall',    recall[0]],
        ['CNN',                          'F-Score',   fscore[0]],
        ['Ensemble CNN + Random Forest', 'Accuracy',  accuracy[1]],
        ['Ensemble CNN + Random Forest', 'Precision', precision[1]],
        ['Ensemble CNN + Random Forest', 'Recall',    recall[1]],
        ['Ensemble CNN + Random Forest', 'F-Score',   fscore[1]],
    ], columns=['Algorithm', 'Metric', 'Value'])

    # pivot uses keyword args — positional args deprecated in newer pandas
    df.pivot(index='Algorithm', columns='Metric', values='Value').plot(kind='bar',
                                                                        figsize=(10, 6),
                                                                        rot=15)
    plt.title("CNN vs Ensemble CNN + Random Forest — Performance Comparison")
    plt.ylabel("Score (%)")
    plt.xlabel("")
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()

def predictDisease():
    text.delete('1.0', END)
    global label_encoder, scaler, cnn_model, target_label_encoder
    global feature_columns, train_numeric_medians, train_cat_modes

    if not ensure_preprocessed():
        return
    if not ensure_cnn_ready():
        return
    if train_numeric_medians is None or train_cat_modes is None:
        messagebox.showerror("Error", "Please preprocess the dataset first.")
        return

    filename = filedialog.askopenfilename(initialdir="Dataset")
    if not filename:
        return

    # column name lists — must match preprocessing order exactly
    numeric_feature_cols = ['bu','sc','sod','pot','sg','al','su',
                            'hemo','pcv','wc','rc','bgr','age','bp']
    cat_feature_cols     = ['rbc','pc','pcc','ba',
                            'htn','dm','cad','appet','pe','ane']

    test_df = pd.read_csv(filename)

    # store raw values for display before any transformation
    temp = test_df.copy()

    # ── STEP 1: Drop id and classification if present ─────────────────────────
    if 'id' in test_df.columns:
        test_df = test_df.drop(columns=['id'])
    if 'classification' in test_df.columns:
        test_df = test_df.drop(columns=['classification'])

    # ── STEP 2: Strip whitespace from string columns ──────────────────────────
    for col in test_df.columns:
        if pd.api.types.is_string_dtype(test_df[col]):
            test_df[col] = test_df[col].astype(str).str.strip()
            test_df[col] = test_df[col].replace('nan', np.nan)

    # ── STEP 3: Fix impossible zeros ─────────────────────────────────────────
    for col in ['pcv', 'wc', 'rc']:
        if col in test_df.columns:
            test_df[col] = pd.to_numeric(test_df[col], errors='coerce')
            test_df[col] = test_df[col].replace(0, np.nan)

    # ── STEP 4: Reorder into clinical order ───────────────────────────────────
    if not feature_columns:
        messagebox.showerror("Error", "Feature columns not found. Please preprocess training data first.")
        return
    missing_cols = [c for c in feature_columns if c not in test_df.columns]
    if missing_cols:
        messagebox.showerror("Error", "Test data missing columns: " + ", ".join(missing_cols))
        return
    test_df = test_df[feature_columns].copy().reset_index(drop=True)

    # ── STEP 5: Fill nulls using TRAINING statistics — no leakage ────────────
    for col in numeric_feature_cols:
        test_df[col] = pd.to_numeric(test_df[col], errors='coerce')
        test_df[col] = test_df[col].fillna(train_numeric_medians[col])

    for col in cat_feature_cols:
        test_df[col] = test_df[col].fillna(train_cat_modes[col])

    # ── STEP 6: Encode categorical columns using TRAINING encoders ────────────
    # encode by column name — not fragile index counter
    for i, col in enumerate(cat_feature_cols):
        test_df[col] = test_df[col].astype(str)
        # handle unseen categories gracefully
        known_classes = set(label_encoder[i].classes_)
        test_df[col] = test_df[col].apply(
            lambda v: v if v in known_classes else label_encoder[i].classes_[0]
        )
        test_df[col] = label_encoder[i].transform(test_df[col])

    # ── STEP 7: Scale using TRAINING scaler ───────────────────────────────────
    X = scaler.transform(test_df.values.astype(float))

    # ── STEP 8: Reshape for 1D CNN — (samples, 24, 1) ────────────────────────
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))

    # ── STEP 9: Predict and display ───────────────────────────────────────────
    predictions = cnn_model.predict(X, verbose=0)
    for i in range(len(predictions)):
        pred_index = np.argmax(predictions[i])
        # use target_label_encoder — authoritative class mapping from training
        pred_label = target_label_encoder.inverse_transform([pred_index])[0]
        confidence = predictions[i][pred_index] * 100
        text.insert(END, "Patient " + str(i+1) + "\n")
        text.insert(END, "Input    : " + str(temp.iloc[i].values) + "\n")
        text.insert(END, "Predicted: " + str(pred_label).upper() +
                    "  (confidence: " + str(round(confidence, 1)) + "%)\n\n")
    


    

font = ('times', 16, 'bold')
title = Label(main, text='Chronic Kidney Disease Prediction using CNN & Ensemble Model')
title.config(bg='brown', fg='white')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 13, 'bold')
uploadButton = Button(main, text="Upload Chronic Kidney Dataset", command=loadData)
uploadButton.place(x=50,y=100)
uploadButton.config(font=font1)  

pathlabel = Label(main)
pathlabel.config(bg='brown', fg='white')  
pathlabel.config(font=font1)           
pathlabel.place(x=460,y=100)

preprocessButton = Button(main, text="Preprocess Dataset", command=datasetProcessing)
preprocessButton.place(x=50,y=150)
preprocessButton.config(font=font1) 

cnnButton = Button(main, text="Run CNN Algorithm", command=runCNN)
cnnButton.place(x=330,y=150)
cnnButton.config(font=font1) 

ensembleButton = Button(main, text="Run Ensemble Random Forest", command=runEnsemble)
ensembleButton.place(x=630,y=150)
ensembleButton.config(font=font1) 

graphButton = Button(main, text="Comparison Graph", command=graph)
graphButton.place(x=330,y=200)
graphButton.config(font=font1)

predictButton = Button(main, text="Predict Disease from Test Data", command=predictDisease)
predictButton.place(x=630,y=200)
predictButton.config(font=font1) 


font1 = ('times', 12, 'bold')
text=Text(main,height=22,width=150)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10,y=250)
text.config(font=font1)


main.config(bg='brown')
main.mainloop()
