import pandas as pd
import os


def combine_files(file_name):
    impairment_names = [
        "no_impairment", 
        "glaucoma", 
        "macular_degeneration", 
        "cognitive_decline", 
        "hand_tremors", 
        "diabetes", 
        "parkinsons"
    ]

    cwd = os.getcwd()
    train_path = os.path.join(cwd, "train")

    combined_df = None
    for impairment in impairment_names:
        imp_file_path = os.path.join(train_path, impairment, file_name)
        imp_df = pd.read_csv(imp_file_path, index_col=False)

        if combined_df is None:
            combined_df = imp_df
        else:
            combined_df = pd.concat([combined_df, imp_df])
    return combined_df
    
# Combining the labels for all impairments in one dataframe
combined_labels_df = combine_files(file_name="labels.csv")
combined_labels_df.to_csv('combined_labels.csv')
#print(combined_labels_df)

# Combining the data for all impairments in one dataframe
combined_data_df = combine_files(file_name="data.csv")
combined_data_df.to_csv('combined_data_df.csv')
#print(combined_data_df)
