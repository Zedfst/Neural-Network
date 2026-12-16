import torch
from src.models.feed_forward_network_pytorch import FFN
from src.data.tabular_processor import TabularPreprocessor
from src.data.tabular_dataset import TabularDataset
from sklearn.model_selection import train_test_split,GridSearchCV
import os
from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch
from torch import optim
from tqdm.auto import tqdm
import mlflow




if __name__=="__main__":

    mlflow.set_experiment("Student drop prediction")



    print('\n\n')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print('\n')

    data_path=os.path.join("data","student_drop.csv")
    data=pd.read_csv(data_path)


    train_df, temp_df = train_test_split(
        data,
        test_size=0.2,
        random_state=42,
        stratify=data["Target"]
    )
    #Validation and test set
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=42,
        stratify=temp_df["Target"]
    )

    tabular_processor=TabularPreprocessor()
    X_train,Y_train=tabular_processor.fit(train_df,"Target")
    X_val,Y_val=tabular_processor.fit(val_df,"Target")
    X_test,Y_test=tabular_processor.fit(test_df,"Target")

    train_dataset = TabularDataset(X_train, Y_train)
    val_dataset = TabularDataset(X_val, Y_val)
    test_dataset = TabularDataset(X_test, Y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False
    )

    print(f"Dimension de la matrice des features d'entraînement {X_train.shape}")
    print(f"Dimension de la matrice des features de test {X_test.shape}")
    print(f"Dimension de la matrice des cibles d'entraînement  {Y_train.shape}")
    print(f"Dimension de la matrice des cibles de test {Y_test.shape}")

    print('\n')

    print('Training...',flush=True)

    model=FFN(tabular_processor.num_features,tabular_processor.num_classes)
    #Load model to the available device
    model = model.to(device)


    

    epochs=50

    best_val_loss = float("inf")
    early_stop_counter = 0


    params = {
        "epochs": 5,
        "learning_rate": 1e-3,
        "batch_size": 64,
        "optimizer": "SGD",
        "model_type": "MLP",
        "hidden_units": [512, 512],
    }
    #Error function
    criterion = nn.CrossEntropyLoss()

    #Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-5
    )



    # Epoch progress bar
    progress_bar = tqdm(range(epochs), desc="Training Progress",leave=True)

    with mlflow.start_run() as run:

        mlflow.log_params(params)


        for epoch in progress_bar:

            model.train()

            train_loss = 0.0
            train_correct = 0
            train_total = 0


            train_bar = tqdm(
                train_loader,
                desc=f"Epoch {epoch+1}/{epochs} [Train]",
                leave=True
            )

            for batch_index,(X, Y) in enumerate(train_loader):

                #Load the featuures and the target into the available device
                X = X.to(device)
                Y = Y.to(device)

                optimizer.zero_grad()

                #Prediction
                outputs = model(X)
                #Error calculation
                loss = criterion(outputs, Y)
                #Gradient calculation
                loss.backward()
                #Weight update
                optimizer.step()

                train_loss += loss.item() * X.size(0)

                predictions = torch.argmax(outputs, dim=1)

                train_correct +=(predictions == torch.argmax(Y, dim=1)).sum().item()
                train_total += Y.size(0)

                # Live training metrics
                current_loss = train_loss / train_total
                current_accuracy = train_correct / train_total

                # if batch_index % 100 == 0:
                #     batch_loss = train_loss / (batch_index + 1)
                #     batch_acc = 100.0 * train_correct / train_total
                #     mlflow.log_metrics(
                #         {"batch_loss": batch_loss, "batch_accuracy": batch_acc},
                #         step=epoch * len(train_loader) + batch_index,
                #     )

                # train_bar.set_postfix(
                #     loss=f"{current_loss:.4f}",
                #     accuracy=f"{current_accuracy:.4f}"
                # )


            train_loss /= train_total
            train_accuracy = train_correct / train_total

            model.eval()

            val_loss = 0.0
            val_correct = 0
            val_total = 0

            # val_bar = tqdm(
            #     val_loader,
            #     desc=f"Epoch {epoch+1}/{epochs} [Valid]",
            #     leave=True
            # )


            with torch.no_grad():

                for X, Y in val_loader:

                    X = X.to(device)
                    y = Y.to(device)

                    outputs = model(X)

                    loss = criterion(outputs, Y)

                    val_loss += loss.item() * X.size(0)

                    predictions = torch.argmax(outputs, dim=1)

                    val_correct += (predictions == torch.argmax(Y, dim=1)).sum().item()
                    val_total += y.size(0)


                # val_bar.set_postfix(
                #     val_loss=f"{current_loss:.4f}",
                #     val_accuracy=f"{current_accuracy:.4f}"
                # )


            val_loss /= val_total
            val_accuracy = val_correct / val_total

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "val_loss": val_accuracy,
                    "val_accuracy": val_loss,
                },
                step=epoch,
            )

            mlflow.pytorch.log_model(model, name=f"checkpoint_{epoch}",input_example=X[:2].cpu().numpy(),serialization_format="pt2",)

        model_info = mlflow.pytorch.log_model(model, name="final_model")

        # progress_bar.set_postfix({
        #     "Train Loss": f"{train_loss:.4f}",
        #     # "Val Loss": f"{val_loss:.4f}",
        #     # "Train Acc": f"{train_accuracy:.4f}",
        #     # "Val Acc": f"{val_accuracy:.4f}"
        # })

        # if val_loss < best_val_loss:

        #     best_val_loss = val_loss

        #     early_stop_counter = 0

        #     torch.save(
        #         model.state_dict(),
        #         save_path
        #     )

        # else:

        #     early_stop_counter += 1
