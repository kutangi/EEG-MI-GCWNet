import scipy.io as sio
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
import numpy as np
import os
import logging
from collections import OrderedDict
from braindecode.datasets.bbci import BBCIDataset
from braindecode.datautil.trial_segment import \
    create_signal_target_from_raw_mne
from braindecode.mne_ext.signalproc import mne_apply, resample_cnt
from braindecode.datautil.signalproc import exponential_running_standardize
from braindecode.datautil.signalproc import highpass_cnt
from mne import Annotations

# %%
def get_data(path, subject, datatype='A', LOSO=False, isStandard=True):
    """
    Load dataset based on type and subject information.

    Parameters:
    - path: Path to dataset
    - subject: Subject ID
    - datatype: 'BCI2a' for 2a dataset, 'BCI2b' for 2b dataset, 'HGD' for HGD dataset
    - LOSO: Whether to perform Leave-One-Subject-Out cross-validation
    - isStandard: Whether to standardize the data

    Returns:
    - X_train_tensor, y_train_onehot_tensor, X_test_tensor, y_test_onehot_tensor
    """
    if datatype == 'BCI2a':
        return get_data_2a(path, subject, LOSO, isStandard)
    elif datatype == 'BCI2b':
        return get_data_2b(path, subject, LOSO, isStandard)
    elif datatype == 'HGD':
        return get_data_HGD(path, subject, LOSO, isStandard)
    else:
        raise ValueError("Invalid datatype. Please use 'BCI2a', 'BCI2b', or 'HGD'.")


def standardize_data(X_train, X_test, channels):
    """
    Standardize EEG data using z-score normalization.

    Parameters:
    - X_train: Training data tensor [Trials, MI-tasks, Channels, Time points]
    - X_test: Test data tensor [Trials, MI-tasks, Channels, Time points]
    - channels: Number of EEG channels

    Returns:
    - X_train: Standardized training data
    - X_test: Standardized test data
    """
    for j in range(channels):
        scaler = StandardScaler()

        # Fit scaler only on training data (ensuring test data remains unseen)
        scaler.fit(X_train[:, 0, j, :])

        # Apply the same transformation to both training and test sets
        X_train[:, 0, j, :] = scaler.transform(X_train[:, 0, j, :])
        X_test[:, 0, j, :] = scaler.transform(X_test[:, 0, j, :])

    return X_train, X_test

def load_data_LOSO(data_path, subject):
    """
    Load data for Leave-One-Subject-Out (LOSO) cross-validation.

    Parameters:
    - data_path: Path to the dataset
    - subject: Subject ID to be left out for testing

    Returns:
    - X_train: Training data (excluding the test subject)
    - y_train: Training labels
    - X_test: Test data (from the left-out subject)
    - y_test: Test labels
    """
    X_train, y_train = None, None  # Initialize training data and labels

    for sub in range(9):  # Iterate over all subjects (0 to 8)
        path = data_path + 's' + str(sub + 1) + '/'  # Subject-specific path

        # Load training and test data for the current subject
        X1, y1 = load_data(path, sub + 1, True)  # Training part
        X2, y2 = load_data(path, sub + 1, False)  # Test part

        # Concatenate both parts to get full data for this subject
        X = np.concatenate((X1, X2), axis=0)
        y = np.concatenate((y1, y2), axis=0)

        if sub == subject:
            # Assign data of the specified subject as the test set
            X_test = X
            y_test = y
        elif X_train is None:
            # First subject's data becomes the initial training set
            X_train = X
            y_train = y
        else:
            # Append subsequent subjects' data to the training set
            X_train = np.concatenate((X_train, X), axis=0)
            y_train = np.concatenate((y_train, y), axis=0)

    return X_train, y_train, X_test, y_test


def read_2b_data(dir_path, n_sub, training):
    """
    Load BCI Competition IV 2b dataset for a given subject.

    Parameters:
    - dir_path: Path to the dataset directory
    - n_sub: Subject ID
    - training: Boolean flag to determine whether to load training or evaluation data

    Returns:
    - data: EEG signal data
    - label: Corresponding labels
    """
    if training:
        a = sio.loadmat(dir_path + 'B0' + str(n_sub) + 'T.mat')  # Load training data
    else:
        a = sio.loadmat(dir_path + 'B0' + str(n_sub) + 'E.mat')  # Load evaluation data

    data = a['data']
    label = a['label']

    return data, label


def get_data_2b(path, subject, LOSO=False, isStandard=True):
    """
    Load and preprocess BCI Competition IV 2b dataset for a given subject.

    Parameters:
    - path: Path to dataset
    - subject: Subject ID
    - LOSO: Whether to perform Leave-One-Subject-Out cross-validation
    - isStandard: Whether to standardize the data

    Returns:
    - X_train: Training data tensor
    - None (placeholder)
    - y_train_onehot_tensor: One-hot encoded training labels
    - X_test: Test data tensor
    - None (placeholder)
    - y_test_onehot_tensor: One-hot encoded test labels
    """
    if LOSO:
        X_train, y_train, X_test, y_test = load_data_LOSO(path, subject)
    else:
        path = os.path.join(path, 's{:}/'.format(subject + 1))  # Construct subject-specific path
        X_train, y_train = read_2b_data(path, subject + 1, True)  # Load training data
        X_test, y_test = read_2b_data(path, subject + 1, False)  # Load test data

    # Reshape training data
    N_tr, N_ch, N_T = X_train.shape
    X_train = X_train[:, :, :].reshape(N_tr, 1, N_ch, N_T)

    # Convert training labels to one-hot encoding (assuming labels start from 1)
    y_train_onehot = (y_train - 1).astype(int)
    y_train_onehot_tensor = F.one_hot(torch.tensor(y_train_onehot, dtype=torch.long).squeeze(), num_classes=2).float()

    # Reshape test data
    N_tr, N_ch, N_T = X_test.shape
    X_test = X_test[:, :, :].reshape(N_tr, 1, N_ch, N_T)

    # Convert test labels to one-hot encoding (assuming labels start from 1)
    y_test_onehot = (y_test - 1).astype(int)
    y_test_onehot_tensor = F.one_hot(torch.tensor(y_test_onehot, dtype=torch.long).squeeze(), num_classes=2).float()

    # Standardize data if required
    if isStandard:
        X_train, X_test = standardize_data(X_train, X_test, N_ch)

    return X_train, None, y_train_onehot_tensor, X_test, None, y_test_onehot_tensor


def load_data(data_path, subject, training, all_trials=True):
    """
    Load EEG data from BCI Competition IV 2a dataset.

    Parameters:
    - data_path: Path to the dataset
    - subject: Subject ID (1-based index)
    - training: Boolean flag indicating if loading training data (True) or test data (False)
    - all_trials: Whether to include trials with artifacts

    Returns:
    - data_return: EEG data array [Trials, Channels, Time Points]
    - class_return: Corresponding labels for each trial
    """
    n_channels = 22  # Number of EEG channels
    n_tests = 6 * 48  # Maximum number of trials
    window_length = 7 * 250  # 7 seconds of data at 250Hz sampling rate

    class_return = np.zeros(n_tests)
    data_return = np.zeros((n_tests, n_channels, window_length))
    no_valid_trial = 0

    # Load .mat file based on training or testing phase
    file_suffix = 'T' if training else 'E'
    a = sio.loadmat(f"{data_path}A0{subject}{file_suffix}.mat")
    a_data = a['data']

    for ii in range(a_data.size):
        a_data1 = a_data[0, ii]
        a_data2 = [a_data1[0, 0]]
        a_data3 = a_data2[0]
        a_X = a_data3[0]  # EEG signal data
        a_trial = a_data3[1]  # Trial start indices
        a_y = a_data3[2]  # Trial labels
        a_artifacts = a_data3[5]  # Artifact presence indicator

        for trial in range(a_trial.size):
            if a_artifacts[trial] != 0 and not all_trials:
                continue  # Skip trials with artifacts if filtering is enabled

            start_idx = int(a_trial[trial])
            data_return[no_valid_trial, :, :] = np.transpose(a_X[start_idx:(start_idx + window_length), :22])
            class_return[no_valid_trial] = int(a_y[trial])
            no_valid_trial += 1

    return data_return[:no_valid_trial, :, :], class_return[:no_valid_trial]


def get_data_2a(path, subject, LOSO=False, isStandard=True):
    """
    Load and preprocess BCI Competition IV 2a dataset.

    Parameters:
    - path: Path to dataset
    - subject: Subject ID (0-based index)
    - LOSO: Whether to perform Leave-One-Subject-Out cross-validation
    - isStandard: Whether to standardize the data

    Returns:
    - X_train_tensor: Training data tensor
    - y_train: Training labels
    - y_train_onehot_tensor: One-hot encoded training labels
    - X_test_tensor: Test data tensor
    - y_test: Test labels
    - y_test_onehot_tensor: One-hot encoded test labels
    """
    # Define dataset parameters
    fs = 250  # Sampling rate (Hz)
    t1, t2 = int(1.5 * fs), int(6 * fs)  # Define motor imagery (MI) time window
    T = t2 - t1  # Length of MI trial in time points

    if LOSO:
        X_train, y_train, X_test, y_test = load_data_LOSO(path, subject)
    else:
        path = os.path.join(path, f's{subject + 1}/')
        X_train, y_train = load_data(path, subject + 1, True)
        X_test, y_test = load_data(path, subject + 1, False)

    # Reshape data to match model input format
    N_tr, N_ch, _ = X_train.shape
    X_train = X_train[:, :, t1:t2].reshape(N_tr, 1, N_ch, T)

    N_test, N_ch, _ = X_test.shape
    X_test = X_test[:, :, t1:t2].reshape(N_test, 1, N_ch, T)

    # Convert labels to one-hot encoding (adjusting labels to start from 0)
    y_train_onehot = (y_train - 1).astype(int)
    y_train_onehot_tensor = F.one_hot(torch.tensor(y_train_onehot, dtype=torch.long), num_classes=4).float()

    y_test_onehot = (y_test - 1).astype(int)
    y_test_onehot_tensor = F.one_hot(torch.tensor(y_test_onehot, dtype=torch.long), num_classes=4).float()

    # Standardize data if required
    if isStandard:
        X_train, X_test = standardize_data(X_train, X_test, N_ch)

    # Convert numpy arrays to PyTorch tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

    return X_train_tensor, y_train, y_train_onehot_tensor, X_test_tensor, y_test, y_test_onehot_tensor

def load_HGD_data(data_path, subject, training, low_cut_hz=0, debug=False):
    log = logging.getLogger(__name__)
    if training:
        filename = (data_path + 'train/{}.mat'.format(subject))
    else:
        filename = (data_path + 'test/{}.mat'.format(subject))
    load_sensor_names = None
    loader = BBCIDataset(filename, load_sensor_names=load_sensor_names)
    cnt2 = loader.load()
    #cnt = resample_cnt(cnt1, 250.0)
    marker_def = OrderedDict([('Right Hand', [1]), ('Left Hand', [2],),
                              ('Rest', [3]), ('Feet', [4])])
    clean_ival = [0, 4000]
    set_for_cleaning = create_signal_target_from_raw_mne(cnt2, marker_def,
                                                         clean_ival)
    clean_trial_mask = np.max(np.abs(set_for_cleaning.X), axis=(1, 2)) < 800
    C_sensors = ['FC5', 'FC1', 'FC2', 'FC6', 'C3', 'C4', 'CP5',
                 'CP1', 'CP2', 'CP6', 'FC3', 'FCz', 'FC4', 'C5', 'C1', 'C2',
                 'C6',
                 'CP3', 'CPz', 'CP4', 'FFC5h', 'FFC3h', 'FFC4h', 'FFC6h',
                 'FCC5h',
                 'FCC3h', 'FCC4h', 'FCC6h', 'CCP5h', 'CCP3h', 'CCP4h', 'CCP6h',
                 'CPP5h',
                 'CPP3h', 'CPP4h', 'CPP6h', 'FFC1h', 'FFC2h', 'FCC1h', 'FCC2h',
                 'CCP1h',
                 'CCP2h', 'CPP1h', 'CPP2h']
    cnt1 = cnt2.pick_channels(C_sensors)
    cnt1 = resample_cnt(cnt1, 250)
    #cnt1.info['sfreq'] = 250
    cnt1 = mne_apply(
        lambda a: highpass_cnt(a, low_cut_hz, cnt1.info['sfreq'], filt_order=3, axis=1),cnt1)
    cnt1 = mne_apply(
        lambda a: exponential_running_standardize(a.T, factor_new=1e-3,init_block_size=1000,eps=1e-4).T,cnt1)
    ival = [-500, 4000]

    dataset = create_signal_target_from_raw_mne(cnt1, marker_def, ival)
    dataset.X = dataset.X[clean_trial_mask]
    dataset.y = dataset.y[clean_trial_mask]
    return dataset.X, dataset.y

def get_data_HGD(path, subject, LOSO=False, isStandard=True):
    if LOSO:
        X_train, y_train, X_test, y_test = load_data_LOSO(path, subject)
    else:
        X_train, y_train = load_HGD_data(path, subject + 1, True)
        X_test, y_test = load_HGD_data(path, subject + 1, False)

    N_tr, N_ch, T = X_train.shape
    X_train = X_train.reshape(N_tr, 1, N_ch, T)
    y_train_onehot_tensor = F.one_hot(torch.tensor(y_train, dtype=torch.long), num_classes=4).float()
    # Prepare testing data
    N_tr, N_ch, T = X_test.shape
    X_test = X_test.reshape(N_tr, 1, N_ch, T)
    y_test_onehot_tensor = F.one_hot(torch.tensor(y_test, dtype=torch.long), num_classes=4).float()
    # Standardize the data
    if isStandard:
        X_train, X_test = standardize_data(X_train, X_test, N_ch)
    return X_train, y_train, y_train_onehot_tensor, X_test, y_test, y_test_onehot_tensor


