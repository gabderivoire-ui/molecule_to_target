#IMPORT
import os
import pandas as pd
from molecule_to_target.registry import load_csv, write_df_to_csv
from sklearn.model_selection import train_test_split

path_train_csv = os.getenv("PATH_TRAIN_DATA")
path_test_csv = os.getenv("PATH_TEST_DATA")


#DS_CLEANED_ALL_COL=['activity_id', 'molecule_chembl_id', 'canonical_smiles','target_chembl_id', 'standard_type', 'pchembl_value','target_protein_family', 'confidence_score', 'binding_label']
#X_COL_LIST=['canonical_smiles', 'pchembl_value']
#Y_COL_LIST=['target_protein_family']





def split_cleaned_csv_train_test(data_clean_saved_csv_path, test_size_param=0.2, save_csv="NO"):
    """
        This function accesses to the saved data_cleaned csv and
        split it into a train and a test dataset which are written
        results saved in cvs files if save_csv="YES", default "NO"
        test_size is a parameter - default = 0.2 (20%)
        return -1, error msg, empty train and test datasets if test_size_param not valid
        return 0, OK, train and test datasets if test_size_param not valid
    """

    train = pd.DataFrame()
    test = train
    #print(test_size_param)
    """
        check that test_size is a numeric between 0.1 and 0.4, if not
        return -1, error msg, empty test and train datasets
    """
    if not isinstance(test_size_param, (int, float)) or not (0.1 <= test_size_param <= 0.4):
        return(-1, "test_size must be a numeric value between 0.1 and 0.4", train, test)
    else:
        df = load_csv(data_clean_saved_csv_path)
        train, test = train_test_split(df,
                                       test_size=test_size_param,
                                       random_state=42)
        if save_csv == "YES":
            write_df_to_csv(train, path_train_csv)
            write_df_to_csv(test, path_test_csv)
        return(0, "OK", train, test)


def X_y_train_test(csv_path, test_size_param=0.2, save_csv="NO"):
    """
        This function creates a X selecting some features in parameter and a y selecting a target
        and train_test split it
        outputs are writtent in csv if save_csv="YES", default "NO"
        return -1, error msg, empty X_train, X_test, y_train, y_test if test_size_param not valid
        return 0, OK, X_train, X_test, y_train, y_test datasets if test_size_param valid



        X_COL_LIST and Y_COL_LIST are in .env


    """

    X_COL_LIST = os.getenv("X_COL_LIST")
    Y_COL_LIST = os.getenv("Y_COL_LIST")
    #print(X_COL_LIST)

    df = load_csv(csv_path)

    X = pd.DataFrame()
    y = pd.DataFrame()
    X_train = pd.DataFrame()
    y_train = pd.DataFrame()
    X_test = pd.DataFrame()
    y_test = pd.DataFrame()

    if not isinstance(test_size_param, (int, float)) or not (0.1 <= test_size_param <= 0.4):
        return(-1, "test_size must be a numeric value between 0.1 and 0.4", X_train, X_test, y_train, y_test)


    for col in [X_COL_LIST]:
        X[col] = df[col]
    for col in [Y_COL_LIST]:
        y[col] = df[col]


    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size_param,
        random_state=42
        )

    path_X_Train_split_csv = os.getenv("X_TRAIN_SPLIT_CSV")
    path_X_test_split_csv = os.getenv("X_TEST_SPLIT_CSV")
    path_y_Train_split_csv = os.getenv("Y_TRAIN_SPLIT_CSV")
    path_y_Test_split_csv = os.getenv("Y_TEST_SPLIT_CSV")

    if save_csv == "YES":
        write_df_to_csv(X_train, path_X_Train_split_csv)
        write_df_to_csv(X_test, path_X_test_split_csv)
        write_df_to_csv(y_train, path_y_Train_split_csv)
        write_df_to_csv(y_test, path_y_Test_split_csv)

    return(0, "OK", X_train, X_test, y_train, y_test)
