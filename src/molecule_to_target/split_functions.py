#IMPORT
import os
import pandas as pd
from molecule_to_target.registry import load_csv, write_df_to_csv
from sklearn.model_selection import train_test_split

path_train_csv = os.getenv("PATH_TRAIN_DATA")
path_test_csv = os.getenv("PATH_TEST_DATA")

def split_cleaned_csv_train_test(data_clean_saved_csv_path, test_size_param=0.2):
    """
        This function accesses to the saved data_cleaned csv and
        split it into a train and a test dataset which are written
        in cvs files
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
        write_df_to_csv(train, path_train_csv)
        write_df_to_csv(test, path_test_csv)
        return(0, "OK", train, test)
