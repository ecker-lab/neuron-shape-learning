import pickle
import logging
import numpy as np
from tqdm import tqdm
import pandas as pd
from pathlib import Path
import matplotlib.pylab as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, cross_val_predict, KFold
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.svm import SVC

import warnings
warnings.filterwarnings('ignore')
logging.getLogger('matplotlib.font_manager').disabled = True
logging.getLogger('matplotlib').disabled = True
logging.getLogger().setLevel(logging.INFO)

ri_label_names = {0: 'neuron', 1: 'reconstruction_issue'}
ritype2int = {
    'exc': 0,
    'inh': 0,
    'ri': 1,
}

ei_label_names = {0: 'exc', 1: 'inh'}
eitype2int = {
    'exc': 0,
    'inh': 1,
}

layer_label_names = {0: 'L23', 1: 'L4', 2: 'L5', 3: 'L6'}
layer2int = {'L23': 0, 'L4': 1, 'L5': 2, 'L6': 3}

celltype_label_names = {0: '23P', 1: '4P', 2: '5P-IT', 3: '5P-NP', 4: '5P-PT', 5: '6P-CT', 6: '6P-IT'}#, 7: 'WM-P'}
celltype2int = {'23P': 0, '4P': 1, '5P-IT': 2, '5P-NP': 3, '5P-PT': 4, '6P-CT': 5, '6P-IT': 6}#, 'WM-P': 7}


def run_ri_classifier(df_classifier, df, path):
    '''Classifier: Whole versus incomplete neuron.
    '''
    # Prepare data.
    latents = np.stack(df_classifier['latent_emb'].values).astype(float)
    labels =  np.stack([ritype2int[label] for label in df_classifier['cell_type_coarse'].values])

    df = run_classifier_pipeline(latents, labels, 'accuracy', df, ri_label_names, 'ri', path)

    return df


def run_ei_classifier(df_classifier, df, path):
    '''Classifier: Excitatory versus inhibitory neuron.
    '''
    df_classifier = df_classifier[df_classifier['cell_type_coarse'] != 'ri']
    
    # Prepare data.
    latents1 = np.stack(df_classifier['latent_emb'].values).astype(float)
    latents2 = np.stack(df_classifier[['syn_density_shaft_after_proof', 'spine_density_after_proof']].values).astype(float)
    latents = np.concatenate([latents1, latents2], axis=1)
    
    labels = np.stack([eitype2int[label] for label in df_classifier['cell_type_coarse'].values])

    df = run_classifier_pipeline(latents, labels, 'balanced_accuracy', df, ei_label_names, 'cell_type_coarse', path)
    
    return df


def run_layer_classifier(df_classifier, df, path):
    '''Classifier: Cortical layers.
    '''
    df_classifier = df_classifier[(df_classifier['cell_type_coarse'] == 'exc')]
    
    # Prepare data.
    latents = np.stack(df_classifier['latent_emb'].values).astype(float)
    labels = np.stack([layer2int[label] for label in df_classifier['layer'].values])

    df = run_classifier_pipeline(latents, labels, 'balanced_accuracy', df, layer_label_names, 'layer', path)
    
    return df


def run_cell_type_classifier(df_classifier, df, path):
    '''Classifier: Excitatory cell type.
    '''
    df_classifier = df_classifier[(df_classifier['cell_type_coarse'] == 'exc')]
    
    # Prepare data.
    latents = np.stack(df_classifier['latent_emb'].values).astype(float)
    labels = np.stack([celltype2int[label] for label in df_classifier['cell_type'].values])

    df = run_classifier_pipeline(latents, labels, 'balanced_accuracy', df, celltype_label_names, 'cell_type', path)
    
    return df


def run_classifier_pipeline(latents, labels, metric, df, label_names, classification_type, path):
    out_path = Path(path, 'classifier')
    out_path.mkdir(parents=True, exist_ok=True)

    logging.info(f'Run cross-validation for {classification_type}-classifier.')
    model_class, acc, params, predictions = run_crossvalidation(latents, labels, metric)
    logging.info(f'Best model: {model_class} with accuracy {acc:.4f} and parameters {params}.')

    logging.info('Plot confusion matrix.')
    df_cm = pd.DataFrame()
    df_cm[f'{classification_type}_cm_prediction'] = predictions
    df_cm[f'{classification_type}_cm_labels'] = labels
    df_cm.to_pickle(Path(out_path, f'{classification_type}_cm.pkl'))
    plot_confusion(predictions, labels, label_names, classification_type, out_path)

    logging.info('Fit best model.')
    model = fit_best_parameters(model_class, params, latents, labels)
    
    logging.info('Run prediction for all neurons.')
    df = predict(model, df, label_names, classification_type)
    
    # Save model and results.
    file = Path(out_path, f'classifier_{classification_type}.pkl')
    with open(file, 'wb') as f:
        pickle.dump(model, f)
        
    file = Path(out_path, f'classifier_{classification_type}.txt')
    with open(file, 'w') as f:
        f.write(f'{model_class}\n')
        f.write(f'{acc}\n')
        f.write(f'{params}\n')
    
    return df


def predict(model, df, label_names, classification_type):
    all_latents = np.stack(df['latent_emb'].values).astype(float)
    
    if classification_type == 'cell_type_coarse':
        latents2 = np.stack(df[['syn_density_shaft_after_proof', 'spine_density_after_proof']].values).astype(float)
        all_latents = np.concatenate([all_latents, latents2], axis=1)
    
    all_preds = model.predict(all_latents)
    preds = np.stack([label_names[p] for p in all_preds])
    df[f'{classification_type}_prediction'] = preds
    logging.info(f'Prediction stats: {np.unique(preds, return_counts=True)}.')
    return df


def fit_best_parameters(model_class, params, latents, labels):
    model = model_class(random_state=0, **params)
    model.fit(latents, labels)
    return model


def run_crossvalidation(latents, labels, metric):
    
    assert metric in ['accuracy', 'balanced_accuracy']
    
    # Run cross-validation over logisitic regression.
    acc_lg, params_lg, preds = crossvalidate_lg(latents, labels, metric)

    # Run cross-validation over random forest.
    acc_rf, params_rf, preds = crossvalidate_rf(latents, labels, metric)

    # Run cross-validation over support vector machine.
    acc_svm, params_svm, preds = crossvalidate_svm(latents, labels, metric)

    # Select best model.
    idx = np.argmax([acc_lg, acc_rf, acc_svm])
    
    if idx == 0:
        return LogisticRegression, acc_lg, params_lg, preds
    elif idx == 1:
        return RandomForestClassifier, acc_rf, params_rf, preds
    else:
        return SVC, acc_svm, params_svm, preds


def crossvalidate_svm(latents, labels, metric):
    ''' Perform grid search to find best hyperparameters given validation set.
    '''
    
    Cs = [0.5, 1, 3, 5, 10, 20, 30]
    degrees = [2, 3, 5, 7, 10]#, 20]
    class_weights = [None, 'balanced']
    kernels = ['rbf', 'poly']
    
    best_val_acc = 0
    for C in tqdm(Cs):
        for class_weight in class_weights:
            for kernel in kernels:
                for degree in degrees:
                    if kernel != 'poly':
                        continue

                    clf = SVC(C=C, kernel=kernel, degree=degree, class_weight=class_weight, random_state=0)
                    cv = KFold(n_splits=10, shuffle=True)
                    scores = cross_validate(clf, latents, labels, cv=cv, scoring=metric, return_train_score=True)
                    predictions = cross_val_predict(clf, latents, labels, cv=cv)

                    acc = scores['test_score'].mean()

                    if best_val_acc < acc:
                        best_C = C
                        best_class_weight = class_weight
                        best_kernel = kernel
                        best_degree = degree
                        best_val_acc = acc
                        best_predictions = predictions
                        
    return best_val_acc, {'C': best_C, 'class_weight': best_class_weight, 'kernel': best_kernel, 'degree': best_degree}, best_predictions


def crossvalidate_lg(latents, labels, metric):
    ''' Perform grid search to find best hyperparameters given validation set.
    '''
    
    Cs = [0.5, 1., 3., 5., 10., 20., 30.]
    penaltys = ['none', 'l2', 'l1', 'elasticnet']
    class_weights = [None, 'balanced']
    
    best_val_acc = 0
    for C in tqdm(Cs):
        for class_weight in class_weights:
            for penalty in penaltys:

                clf = LogisticRegression(random_state=0, 
                                         C=C, 
                                         penalty=penalty, 
                                         class_weight=class_weight, 
                                         solver='saga',
                                         l1_ratio=0.5)

                cv = KFold(n_splits=10, shuffle=True)
                scores = cross_validate(clf, latents, labels, cv=cv, scoring=metric, return_train_score=True)
                predictions = cross_val_predict(clf, latents, labels, cv=cv)

                acc = scores['test_score'].mean()

                if best_val_acc < acc:
                    best_C = C
                    best_class_weight = class_weight
                    best_penalty = penalty
                    best_val_acc = acc
                    best_predictions = predictions
                        
    return best_val_acc, {'C': best_C, 'class_weight': best_class_weight, 'penalty': best_penalty, 'solver':'saga', 'l1_ratio':0.5}, best_predictions


def crossvalidate_rf(latents, labels, metric):
    ''' Perform grid search to find best hyperparameters given validation set.
    '''
    
    max_depths = [2, 3, 5, 7, 10, 15, 20]
    
    best_val_acc = 0
    for max_depth in tqdm(max_depths):

        clf = RandomForestClassifier(max_depth=max_depth, random_state=0)

        cv = KFold(n_splits=10, shuffle=True)
        scores = cross_validate(clf, latents, labels, cv=cv, scoring=metric, return_train_score=True)
        predictions = cross_val_predict(clf, latents, labels, cv=cv)

        acc = scores['test_score'].mean()

        if best_val_acc < acc:
            best_max_depth = max_depth
            best_val_acc = acc
            best_predictions = predictions
                        
    return best_val_acc, {'max_depth': best_max_depth}, best_predictions


def plot_confusion(predictions, labels, label_names, classification_type, out_path=None):
    ''' Plot confusion matrix.
    '''
    cm = confusion_matrix(labels, predictions)
    cm = np.around(cm.astype('float') / cm.sum(axis=1)[:, np.newaxis], decimals=2)
    
    fig, ax = plt.subplots(1, 1)
    fig.set_figwidth(len(cm[0]) * 1)
    fig.set_figheight(len(cm) * 1)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap=plt.cm.OrRd, ax=ax) 
    ax.set_xticklabels(list(label_names.values()), rotation='vertical')
    ax.set_yticklabels(list(label_names.values()))
    plt.tick_params(axis='both', which='major', labelsize=13)
    plt.xlabel('Predicted label', fontsize=15)
    plt.ylabel('True label', fontsize=15)
    
    if out_path is not None:
        savepath = Path(out_path, f'{classification_type}_confusion_matrix_norm.pdf')
        fig.savefig(savepath, bbox_inches='tight')
    else:
        plt.show()