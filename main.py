import mlflow
from modules.preprocess import preprocessing, split
from modules.evaluate import evaluate_performance
from modules.print_draw import print_data, draw_loss
from models.models import create_nn_model, train_model, model_predict
import pandas as pd
import joblib
from os.path import join as join

mlflow.set_tracking_uri('http://localhost:5000')

train = False
model_name = "model_2025_12"
model_filename = f"{model_name}.pkl"

# Chargement des datasets
# df_old = pd.read_csv(join('data','df_old.csv'))
df_new = pd.read_csv(join('data','df_new.csv'))

# Charger le préprocesseur
preprocessor_loaded = joblib.load(join('models','preprocessor.pkl'))

# preprocesser les data
X, y, _ = preprocessing(df_new)

# split data in train and test dataset
X_train, X_test, y_train, y_test = split(X, y)

with mlflow.start_run():
    run_id = mlflow.active_run().info.run_id

    if train:
        # create a new model
        model = create_nn_model(X_train.shape[1])

        # entraîner le modèle
        model, hist = train_model(model, X_train, y_train, X_val=X_test, y_val=y_test)
        # draw_loss(hist)

        # sauvegarder le modèle
        joblib.dump(model, join('models', model_filename))
        mlflow.sklearn.log_model(model, name=model_name)

    # charger le modèle
    # loaded_model = joblib.load(join('models', model_filename))
    loaded_model = mlflow.sklearn.load_model(f'runs:/{run_id}/{model_name}')

    #%% predire sur les valeurs de train
    y_pred = model_predict(loaded_model, X_train)
    # mesurer les performances MSE, MAE et R²
    perf = evaluate_performance(y_train, y_pred)
    #print_data(perf)
    for metric_name, value in perf.items():
        mlflow.log_metric(f"train_{metric_name}", float(value))

    #%% predire sur les valeurs de tests
    y_pred = model_predict(loaded_model, X_test)
    # mesurer les performances MSE, MAE et R²
    perf = evaluate_performance(y_test, y_pred)
    # print_data(perf)
    for metric_name, value in perf.items():
        mlflow.log_metric(f"test_{metric_name}", float(value))

    #%% WARNING ZONE on test d'entrainer le modèle plus longtemps mais sur les mêmes données
    """
    model2, hist2 = train_model(loaded_model, X_train, y_train, X_val=X_test, y_val=y_test)
    y_pred = model_predict(loaded_model, X_test)
    perf = evaluate_performance(y_test, y_pred)
    print_data(perf, exp_name="exp 2")
    draw_loss(hist2)
    """
