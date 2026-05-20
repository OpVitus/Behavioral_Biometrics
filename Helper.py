import os
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import re
import numpy as np
import sys
import math
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import normalize
import matplotlib.pyplot as plt


path = "/public-datasets/liebers2022ijhci/"

#Die Methode filtert die gesammten Aufnahmen und gibt die Listen der zweihändigen VR Interaktion zurück. Als Parameter wird ein Int mit 1 oder 2 erwartet der für die entsprechende Session steht.
def get_Interactions(session):

    if session == 1:
        filename_list_train_valid = [f for f in os.listdir("/public-datasets/liebers2022ijhci") if "-vr_" in f and "2H_" in f and "_SESSION-1" in f ]
        context_menu_list_train = [f for f in filename_list_train_valid if "ContextMenu" in f]
        keyboard_list_train = [f for f in filename_list_train_valid if "Keyboard" in f]
        reposition_list_train = [f for f in filename_list_train_valid if "Reposition" in f]
        rescale_list_train = [f for f in filename_list_train_valid if "Rescale" in f]
        return context_menu_list_train, keyboard_list_train, reposition_list_train, rescale_list_train

    elif session == 2:
        filename_list_test = [f for f in os.listdir("/public-datasets/liebers2022ijhci") if "-vr_" in f and "2H_" in f and "_SESSION-2" in f ]
        context_menu_list_test = [f for f in filename_list_test if "ContextMenu" in f]
        keyboard_list_test = [f for f in filename_list_test if "Keyboard" in f]
        reposition_list_test = [f for f in filename_list_test if "Reposition" in f]
        rescale_list_test = [f for f in filename_list_test if "Rescale" in f]
        return context_menu_list_test, keyboard_list_test, reposition_list_test, rescale_list_test

#Die Methode bekommt eine Liste mit allen aufnahmen einer interaction übergeben und die Anzahl an wiederholungen die für das training genutz werden soll übergeben.
#Die Methode gibt zwei listen mit filenamen zurück einmal für Training und einmal für die validation
def split_training_data(interaction, reps_for_training):
    if 'Keyboard' in interaction[0]:
        maximum_reps = 6
    else:
        maximum_reps = 12

    if reps_for_training > maximum_reps or reps_for_training < 0:
        raise ValueError("your reps_for_training is invalid. reps_for_training must be between 0 and maximum_reps for this interaction")

    interaction.sort()
    trainings_files = []
    validation_files = []
    
    counter = 0
    for file in interaction:
        if counter < reps_for_training:
            trainings_files.append(file)
        else:
            validation_files.append(file)

        counter += 1

        if counter == maximum_reps:
            counter = 0

    return trainings_files, validation_files
    
# Die Methode gibt die Columns die man zur Verarbeitung nutzen möchte als Liste zurück.
def get_columns_to_keep(interaction):
    dataframe = pd.read_csv(path+interaction[0], sep="\t", low_memory=False)
    return [
    f for f in dataframe.columns
    if (
        # ("Head" in f or "Index" in f or "Thumb" in f) and
        ("Head" in f or "Index" in f or "Thumb" in f or 'Middle' in f or 'Palm' in f or 'Pinky' in f or 'Ring' in f or 'Wrist' in f) and
        # ("Head" in f or "Index" in f or "Thumb" in f or 'Wrist' in f) and
        "quaternion" not in f and
        "Metacarpal" not in f
        )
    ]

# Hier wird die Bodyhight von den Ausgangswerten abgezogen und die Rotation normalisiert
def adjust_wanted_columns_from_dataframe(dataframe, wanted_columns):
    for feature in wanted_columns:
        if "position_" in feature:
            dataframe[feature] -= dataframe[feature].iloc[0]
        
        if "euler_" in feature:
            dataframe[feature] -= dataframe[feature].iloc[0]
            dataframe[feature] = dataframe[feature] % 360
    
    return dataframe

# Nimmt eine Liste mit allen repetitions einer Interaktion entgegen und gibt die max, min Länge aus.
def get_max_min_length_from_interaction(interaction):
    max = None
    min = None
    for file in interaction:
        df = pd.read_csv(path+file, sep="\t", low_memory=False)
        if max is None or len(df) > max:
            max = len(df)
        
        if min is None or len(df) < min:
            min = len(df)
    
    return max, min

# Holt sich das Label einer einzelnen Repetition. 
def get_label(filename):
    match = re.search(r'PID-\d+', filename)
    if match:
        return match.group()

# Die Funktion holt sich alle Labels von einer Liste aus einer Interaktion.
def get_labels_from_folder(liste_mit_file_namen):
    label_list = []
    
    for label in liste_mit_file_namen:
        match = re.search(r'PID-\d+', label)
        if match:
            label_list.append(match.group())

    return np.array(label_list).reshape(-1)

# Die Methode nimmt eine Liste von String Labels und gibt ein One-hot-encoded Array zurück
def hot_coding(labels):
    hot_labels = []
    unique_labels = set(labels)

    my_dict = {}
    for element in unique_labels:
        value = np.zeros(16)
        numbers = re.findall(r'\d+', element)
        value[int(numbers[0])] = 1
        my_dict[element] = value

    for label in labels:
        hot_labels.append(my_dict[label])
        
    return np.array(hot_labels)

# Die methode bekommt ein array mit den Daten die gepadded werden sollen und die Maximallänge auf die gepadded wird.
def pad_data(data, max_length):
    num_rows, num_columns = data.shape

    if num_rows >= max_length:
        return data
    
    num_missing_rows = max_length - num_rows
    padding = np.zeros((num_missing_rows, num_columns))
    padded_data = np.vstack([data, padding])
    
    return padded_data

# Die Methode nimmt ein 2D Numpyarry, die gewünschte Größe der sliding Windows, die Schrittgröße, und einen Threshold ab wann das letzte Window verworfen wird.
# Die Methode gibt ein Array mit allen erstellten Windows aus dem 2D Array zurück
def sliding_window(data, window_size, stride, threshold):
    window_list = []
    window_number = math.ceil(data.shape[0]/window_size)

    for i in range(window_number):
        if i == 0:
            start_row = 0
            end_row = window_size
        else:
            start_row = i * stride 
            end_row = start_row + window_size
            if end_row > data.shape[0]:
                end_row = data.shape[0]
        rows_to_copy = np.copy(data[start_row:end_row, :])     
        window_list.append(rows_to_copy)

    # wenn threshold 1 ist wird immer das letzte window verworfen
    if window_list[-1].shape[0] >= int(window_size * threshold):
        padded_window = pad_data(window_list[-1], window_size)
        window_list[-1] = padded_window
    else:
        del window_list[-1]

    return np.array(window_list) 

# Die Methode bekommt einen Filename als interaction übergeben, die Columns der feature die genutzt werden, die Windowsize, die Schrittgröße und einen Threshold ab wann das letzte Window verworfen wird. 
# Die File wird als df geladen, dann wird das df auf die gewünschten feature reduziert. Danach werden NaN werte durch 0 ersetzt. Das df wird danach normalisiert (Bodyhight wird abgezogen) die interavtion wird in windows aufgeteilt. Jedem Window wird das entsprechende Label zugewiesen. 
# Die Methode git ein tupel zurück. Im ersten eintrag des Tupels ist ein 3D-Array, im zweiten eintrag eine Liste mit den dazugehörigen labels.
def collect_data_from_single_interaction(interaction, wanted_columns, window_size, stride, threshold):
    data_from_all_files = []
    label_list = []
    df = pd.read_csv(path+interaction, sep="\t", low_memory=False)
    df = df[wanted_columns]
    #df.fillna(0, inplace=True)
    df.dropna(how="any", axis=0, inplace=True)
    df = adjust_wanted_columns_from_dataframe(df, wanted_columns)
    scaler = StandardScaler()
    df = scaler.fit_transform(df)
        
    data = sliding_window(np.array(df), window_size, stride, threshold)

    for window in data:
        data_from_all_files.append(window)
        label_list.append(get_label(interaction))

    return np.array(data_from_all_files), label_list


# Hier wird eine ganze liste von Files bearbeitet wie in collect_data_from_single_interaction. Der unterschied beim input ist lediglich die interaction. Dies ist hier eine Liste von filenamen. Der output ist identisch zu collect_data_from_single_interaction
def collect_data_from_interaction(interaction, wanted_columns, window_size, stride, threshold):
    data_from_all_files = []
    label_list = []
    for file in interaction: 

        data, _ = collect_data_from_single_interaction(file, wanted_columns, window_size, stride, threshold)

        for window in data:
            data_from_all_files.append(window)
            label_list.append(get_label(file))
        
    return np.array(data_from_all_files), label_list

# Die Methode nimmt die predicteten windows einer Repetition entgegen und ermittelt den Participant mit der höchsten propability und den Participant mit der größten Mehrheit unter den Windows, und gibt diesen aus.
def majority_voting(windows):
    major_winners = []
    final_winner = None
    
    for window in windows:
        major = sys.float_info.min
        participant = (None, None)
        for i, number in enumerate(window):
            if major < number or major is None:
                major = number
                participant = (i, number)
        major_winners.append(participant)    

    winner_counter = 0
    for winner in major_winners:
        counter = 0
        for sub in major_winners:
            if winner[0] == sub[0]:
                counter += 1
        if counter > winner_counter:
            winner_counter = counter
            final_winner = winner
        elif counter == winner_counter:
            if winner[1] > final_winner[1]:
                final_winner = winner
                
    return ('PID-'+str(final_winner[0]), major_winners)
    
# Die Methode bekommt als Input den selben Input wie collect_data_from_interaction und zusätzlich das Model mit dem predicted wird.
#In der Mehtode wird für jede einzelne File aus der Interaction list das Preprocessing durchgeführt. Danach wird jedes einzelne Window der Repetition predicted. Diese prediction kommt dann in das Majorityvoting. Die Methode gibt insgesamt 4 Listen zurück. 1: die Liste mit den Predicdeten werten nach Majorityvoting. 2: Die liste mit den Richtigen Labels für jede Repetition. 3: Die Liste mit allen ausgewerteten predictions für jedes window. 4: Die liste mit allen wirklichen labels der Windows. 
def predict_interactions(interaction, columns_to_keep, window_size, stride, threshold, trained_model):
    predicted_labels = []
    real_labels = []
    major_winners = []
    window_labels_real  = []
    
    for file in interaction:
        data_single, label_single = collect_data_from_single_interaction(file, columns_to_keep, window_size, stride, threshold)
        real_labels.append(label_single[0])
        prediction = trained_model.predict(data_single)
        fw, mj = majority_voting(prediction)
        predicted_labels.append(fw)
        for mj in mj:
            major_winners.append('PID-'+str(mj[0]))
            window_labels_real.append(label_single[0])

        
    return predicted_labels, real_labels, major_winners, window_labels_real

# Die Methode bekommt als Input den selben Input wie predict_interactions und zusätzlich n_steps, n_length, n_features die für das cnn_lstm modell benötigt werden. 
#In der Mehtode wird für jede einzelne File aus der Interaction list das Preprocessing durchgeführt. Danach wird jedes einzelne Window der Repetition predicted. Diese prediction kommt dann in das Majorityvoting. Die Methode gibt insgesamt 4 Listen zurück. 1: die Liste mit den Predicdeten werten nach Majorityvoting. 2: Die liste mit den Richtigen Labels für jede Repetition. 3: Die Liste mit allen ausgewerteten predictions für jedes window. 4: Die liste mit allen wirklichen labels der Windows. 
def predict_interactions_cnn_lstm(interaction, columns_to_keep, window_size, stride, threshold, trained_model, n_steps, n_length, n_features):
    predicted_labels = []
    real_labels = []
    major_winners = []
    window_labels_real  = []

    for file in interaction:
        data_single, label_single = collect_data_from_single_interaction(file, columns_to_keep, window_size, stride, threshold)
        real_labels.append(label_single[0])
        data_single = data_single.reshape((data_single.shape[0], n_steps, n_length, n_features))
        prediction = trained_model.predict(data_single)
        fw, mj = majority_voting(prediction)
        predicted_labels.append(fw)
        for mj in mj:
            major_winners.append('PID-'+str(mj[0]))
            window_labels_real.append(label_single[0])
        
    return predicted_labels, real_labels, major_winners, window_labels_real

# Kombiniert alle Repetitions einer Interaction zu einem Großen Dataframe und fügt eine spalte mit der PID hinzu.
def combine_dataframes_from_interaction_with_labels(path, interaction_list):
    df_list = []
    for file in interaction_list:
        df = pd.read_csv(path+file, sep="\t", low_memory=False)
        df_list.append(df)
        
    labels = get_labels_from_folder(interaction_list)
    
    for i, dataframe in enumerate(df_list):
        dataframe['Participant'] = labels[i]

    combined = pd.concat(df_list, axis=0)
    return combined