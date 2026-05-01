import numpy as np
import scipy.io as sio


def load_session_2b(content, classlabel):

    NO_channels = 3
    Window_Length = 8*250
    data = content['s'][:,0:3]
    artifact = content['h']['ArtifactSelection'][0,0]
    event_type  = content['h']['EVENT'][0,0] # load signal struct since h.EVENT is not a dict anymore
    TYP = event_type['TYP'].item()
    POS = event_type['POS'].item()
    POS = POS.astype('int') # convert all type to int 64
    TYP = TYP.astype('int')
    classlabel = classlabel['classlabel']
    classlabel = classlabel.astype('int')

    trial_arr   = np.where(TYP==768)[0]
    valid_trial = np.where(artifact==0)[0]
    valid_trial_arr = trial_arr[valid_trial]
    # print(trial_arr.shape)
    valid_trial_arr = trial_arr
    data_return = np.zeros((valid_trial_arr.size, NO_channels, Window_Length))
    class_return = np.zeros((valid_trial_arr.size, 1))
    for trial in range(0, trial_arr.size):
        data_pos= POS[trial].item()
        label_pos = trial
        data_return[trial] = data[data_pos:data_pos + Window_Length, :].T
        class_return[trial] = classlabel[label_pos]
    return data_return, class_return

def load_data_bci_2b(subject,training, D_PATH, L_PATH):
    NO_channels = 3
    Window_Length = 8*250
    session_arr = [1,2,3,4,5]
    data = np.zeros((1, 3, Window_Length))
    label =np.zeros((1,))
    if training:
        for session in range(0, 3):
            content = sio.loadmat(D_PATH+'B0'+str(subject)+'0'+str(session_arr[session])+'T.mat')
            classlabel  = sio.loadmat(L_PATH+'B0'+str(subject)+'0'+str(session_arr[session])+'T.mat')
            data_temp, label_temp = load_session_2b(content, classlabel)
            data = np.vstack((data, data_temp))
            label = np.vstack((label, label_temp))
        data = data[1:]
        label = label[1:]
    else:
        for session in range(3, 5):
            content = sio.loadmat(D_PATH+'B0'+str(subject)+'0'+str(session_arr[session])+'E.mat')
            classlabel   = sio.loadmat(L_PATH+'B0'+str(subject)+'0'+str(session_arr[session])+'E.mat')
            data_temp, label_temp = load_session_2b(content, classlabel)
            data = np.vstack((data, data_temp))
            label = np.vstack((label, label_temp))
        data = data[1:]
        label = label[1:]

    return data, label


