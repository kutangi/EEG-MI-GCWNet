import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, cohen_kappa_score
from process import get_data
from GCWNet import GCWNet
from plt import draw_confusion_matrix, draw_learning_curves, draw_performance_barChart, plot_tsne_visualization
#from CAT1 import CAT
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
torch.cuda.empty_cache()
from torch.optim import lr_scheduler
import re
class Trainer_test:
    def __init__(self, dataset_conf, train_conf, results_path, experiment):
        self.dataset_conf = dataset_conf
        self.train_conf = train_conf
        self.results_path = results_path
        self.experiment = experiment
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.n_sub = dataset_conf.get('n_sub')
        self.data_path = dataset_conf.get('data_path')
        self.isStandard = dataset_conf.get('isStandard')
        self.LOSO = dataset_conf.get('LOSO')
        self.data_type = dataset_conf.get('datatype')
        self.batch_size = train_conf.get('batch_size')
        self.epochs = train_conf.get('epochs')
        self.patience = train_conf.get('patience')
        self.lr = train_conf.get('lr')
        self.LearnCurves = train_conf.get('LearnCurves')
        self.n_train = train_conf.get('n_train')
        self.model_name = train_conf.get('model')
        self.acc = np.zeros((self.n_sub, self.n_train))
        self.kappa = np.zeros((self.n_sub, self.n_train))
        self.f1 = np.zeros((self.n_sub, self.n_train))
        self.best_models_file = open(os.path.join(self.results_path, "best_subjects.txt"), "w")
        self.log_file = open(os.path.join(self.results_path, "log_subjects.txt"), "w")
        self.perf_results_file = open(os.path.join(self.results_path, "perf_allRuns_subjects.npz"), 'wb')

    def get_dataloader(self, X, y):
        X_tensor = torch.as_tensor(X, dtype=torch.float32).to(self.device)
        y_tensor = torch.as_tensor(y, dtype=torch.long).to(self.device)
        dataset = TensorDataset(X_tensor, y_tensor)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
    def train_subject(self, sub):
        print(f'\nTraining on subject {sub + 1}')
        self.log_file.write(f'\nTraining on subject {sub + 1}\n')
        best_subject_acc = 0
        all_features, all_labels = [], []
        bestTrainingHistory = {
            'loss': [],
            'val_loss': [],
            'accuracy': [],
            'val_accuracy': []
        }
        X_train, _, y_train_onehot, X_test, _, y_test_onehot = get_data(self.data_path, sub, self.data_type, self.LOSO, self.isStandard)
        train_loader = self.get_dataloader(X_train, y_train_onehot)
        X_test_tensor = torch.as_tensor(X_test, dtype=torch.float32).to(self.device)
        y_test_tensor= torch.as_tensor(y_test_onehot, dtype=torch.long).cuda()
        model = self.experiment.get_model().to(self.device)
        if torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)
        criterion = nn.CrossEntropyLoss().to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=self.lr, weight_decay=0.00725)
        # scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.001, patience=10, verbose=False)
        in_sub = time.time()
        for train in range(self.n_train):
            in_run = time.time()
            best_run_acc = 0
            patience_counter = 0
            best_model_path = f'{self.results_path}/saved_models/run-{train + 1}/subject-{sub + 1}.pth'
            os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
            for epoch in range(self.epochs):
                model.train()
                running_loss = 0.0
                for batch_X, batch_y in train_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    optimizer.zero_grad()
                    outputs, _ = model(batch_X)
                    loss = criterion(outputs, batch_y.argmax(dim=1))
                    loss.backward()
                    optimizer.step()
                    running_loss += loss.item()
                running_loss /= len(train_loader)
                bestTrainingHistory['loss'].append(running_loss)
                model.eval()

                with torch.no_grad():
                    train_outputs, _ = model(torch.as_tensor(X_train, dtype=torch.float32).to(self.device))
                    y_train_pred = train_outputs.cpu().numpy()
                    y_train_pred_classes = np.argmax(y_train_pred, axis=1)
                    y_train_labels = y_train_onehot.cpu().numpy().argmax(axis=1)
                    train_accuracy = accuracy_score(y_train_labels, y_train_pred_classes)
                    bestTrainingHistory['accuracy'].append(train_accuracy)
                    val_outputs, _ = model(X_test_tensor)
                    val_loss = criterion(val_outputs, y_test_tensor.argmax(dim=1)).item()
                    bestTrainingHistory['val_loss'].append(val_loss)
                    y_pred = val_outputs.cpu().numpy()
                    y_pred_classes = np.argmax(y_pred, axis=1)
                    labels = y_test_onehot.cpu().numpy().argmax(axis=1)
                    val_accuracy = accuracy_score(labels, y_pred_classes)
                    bestTrainingHistory['val_accuracy'].append(val_accuracy)
                    '''print(f'Epoch {epoch + 1}/{self.epochs} - Loss: {running_loss:.4f} | '
                          f'Train Acc: {train_accuracy:.4f} | Train Kappa: {train_kappa:.4f} | Train F1: {train_f1:.4f} | '
                          f'Val Acc: {val_accuracy:.4f} | Val Kappa: {val_kappa:.4f} | Val F1: {val_f1:.4f}')'''
                if val_accuracy > best_run_acc:
                    best_run_acc = val_accuracy
                    patience_counter = 0
                    torch.save(model.state_dict(), best_model_path)
                else:
                    patience_counter += 1
                if patience_counter >= self.patience:
                    print(f'Early stopping at epoch {epoch + 1} for subject {sub + 1}, run {train + 1}')
                    break
            model.load_state_dict(torch.load(best_model_path))
            model.eval()
            with torch.no_grad():
                y_pred, features = model(X_test_tensor)
                y_pred_classes = np.argmax(y_pred.cpu().numpy(), axis=1)
                labels = y_test_onehot.cpu().numpy().argmax(axis=1)
                self.acc[sub, train] = accuracy_score(labels, y_pred_classes)
                self.kappa[sub, train] = cohen_kappa_score(labels, y_pred_classes)
                self.f1[sub, train] = f1_score(labels, y_pred_classes, average='weighted')
                all_features.append(features.cpu().numpy())
                all_labels.append(labels)
            out_run = time.time()
            run_time = (out_run - in_run) / 60
            run_info = (f'Subject: {sub + 1} | Run: {train + 1} | Time: {run_time:.1f} min | '
                        f'Acc: {self.acc[sub, train]:.4f} | '
                        f'Kappa: {self.kappa[sub, train]:.4f} | '
                        f'F1: {self.f1[sub, train]:.4f}')
            print(run_info)
            self.log_file.write(run_info + '\n')
            if best_subject_acc < self.acc[sub, train]:
                best_subject_acc = self.acc[sub, train]
                bestTrainingHistory['val_accuracy'].append(self.acc[sub, train])
        out_sub = time.time()
        total_time = (out_sub - in_sub) / 60
        best_run = np.argmax(self.acc[sub, :])
        self.best_models_file.write(f'saved_models/run-{best_run + 1}/subject-{sub + 1}.pth\n')
        log_info = (f'----------\n'
                    f'Subject: {sub + 1} | Best Run: {best_run + 1} | Time: {total_time:.1f} min\n'
                    f'Best Acc: {self.acc[sub, best_run]:.4f} | '
                    f'Avg Acc: {np.mean(self.acc[sub, :]):.4f} ± {np.std(self.acc[sub, :]):.4f}\n'
                    f'Best Kappa: {self.kappa[sub, best_run]:.4f} | '
                    f'Avg Kappa: {np.mean(self.kappa[sub, :]):.4f} ± {np.std(self.kappa[sub, :]):.4f}\n'
                    f'Best F1: {self.f1[sub, best_run]:.4f} | '
                    f'Avg F1: {np.mean(self.f1[sub, :]):.4f} ± {np.std(self.f1[sub, :]):.4f}\n'
                    f'----------')
        print(log_info)
        self.log_file.write(log_info + '\n')
        if self.LearnCurves:
            print('Plot Learning Curves .......')
            draw_learning_curves(bestTrainingHistory)
            plot_tsne_visualization(all_features, all_labels)
    def train(self):
        start_time = time.time()
        for sub in range(self.n_sub):
            self.train_subject(sub)
        np.savez(self.perf_results_file, acc=self.acc, kappa=self.kappa, f1=self.f1)
        self.best_models_file.close()
        self.log_file.close()
        self.perf_results_file.close()
        print(f"\nTraining completed in {(time.time() - start_time) / 3600:.1f} hours.")

class Test_results:
    def __init__(self, model, dataset_conf, results_path, device=None, all_runs=True):
        self.model = model
        self.dataset_conf = dataset_conf
        self.results_path = results_path
        self.all_runs = all_runs
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.n_classes = dataset_conf.get('n_classes')
        self.n_sub = dataset_conf.get('n_sub')
        self.data_path = dataset_conf.get('data_path')
        self.data_type = dataset_conf.get('datatype')
        self.isStandard = dataset_conf.get('isStandard')
        self.LOSO = dataset_conf.get('LOSO')
        self.best_models_path = os.path.join(results_path, "best_subjects.txt")
        self.log_file_path = os.path.join(results_path, "log_subjects.txt")
        self.acc_best_run = np.zeros(self.n_sub)
        self.kappa_best_run = np.zeros(self.n_sub)
        self.f1_best_run = np.zeros(self.n_sub)  # 🔹 Added F1 score storage
        self.cf_matrix = np.zeros([self.n_sub, self.n_classes, self.n_classes])
        self.model_paths = self.load_best_models()
        if self.all_runs:
            self.load_all_runs_performance()

    def load_best_models(self):
        if not os.path.exists(self.best_models_path):
            raise FileNotFoundError(f"The best model path file {self.best_models_path} does not exist!")

        with open(self.best_models_path, "r") as f:
            return [line.strip() for line in f]

    def load_all_runs_performance(self):
        perf_all_runs_path = os.path.join(self.results_path, "perf_allRuns_subjects.npz")
        if not os.path.exists(perf_all_runs_path):
            raise FileNotFoundError(f"All runs performance data {perf_all_runs_path} does not exist!")
        perf_arrays = np.load(perf_all_runs_path)
        self.acc_all_runs = perf_arrays['acc']
        self.kappa_all_runs = perf_arrays['kappa']
        self.f1_all_runs = perf_arrays['f1']

    def evaluate_subject(self, sub):
        _, _, _, X_test, _, y_test_onehot = get_data(
            self.data_path, sub, self.data_type, self.LOSO, self.isStandard
        )
        X_test_tensor = torch.as_tensor(X_test, dtype=torch.float32).to(self.device)
        y_test_tensor = torch.as_tensor(y_test_onehot.argmax(axis=-1), dtype=torch.long).to(self.device)
        model_path = os.path.join(self.results_path, self.model_paths[sub])
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"The model file {model_path} does not exist!")
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        with torch.no_grad():
            outputs, _ = self.model(X_test_tensor)
            y_pred = outputs.argmax(dim=1).cpu().numpy()
        labels = y_test_tensor.cpu().numpy()
        self.acc_best_run[sub] = accuracy_score(labels, y_pred)
        self.kappa_best_run[sub] = cohen_kappa_score(labels, y_pred)
        self.f1_best_run[sub] = f1_score(labels, y_pred, average='macro')  # 🔹 Calculating F1 score
        self.cf_matrix[sub, :, :] = confusion_matrix(labels, y_pred, normalize='pred')
        match = re.search(r'run-(\d+)', self.model_paths[sub])
        best_run_info = match.group(1) if match else "Unknown"
        info = (f"Subject: {sub + 1}   best_run: {best_run_info}   "
                f"acc: {self.acc_best_run[sub]:.4f}   kappa: {self.kappa_best_run[sub]:.4f}   "
                f"f1: {self.f1_best_run[sub]:.4f}")
        if self.all_runs:
            info += (f"   avg_acc: {np.mean(self.acc_all_runs[sub, :]):.4f} ± {np.std(self.acc_all_runs[sub, :]):.4f} "
                     f"  avg_kappa: {np.mean(self.kappa_all_runs[sub, :]):.4f} ± {np.std(self.kappa_all_runs[sub, :]):.4f} "
                     f"  avg_f1: {np.mean(self.f1_all_runs[sub, :]):.4f} ± {np.std(self.f1_all_runs[sub, :]):.4f}")
        print(info)
        return info

    def run_evaluation(self):
        with open(self.log_file_path, "a") as log_write:
            for sub in range(self.n_sub):
                info = self.evaluate_subject(sub)
                log_write.write('\n' + info)
            avg_info = (f"\nAverage of {self.n_sub} subjects - best runs:\n"
                        f"Accuracy = {np.mean(self.acc_best_run):.4f}   "
                        f"Kappa = {np.mean(self.kappa_best_run):.4f}   "
                        f"F1 Score = {np.mean(self.f1_best_run):.4f}")
            if self.all_runs:
                avg_info += (f"\nAverage of {self.n_sub} subjects x {self.acc_all_runs.shape[1]} runs:\n"
                             f"Accuracy = {np.mean(self.acc_all_runs):.4f}   "
                             f"Kappa = {np.mean(self.kappa_all_runs):.4f}   "
                             f"F1 Score = {np.mean(self.f1_all_runs):.4f}")
            print(avg_info)
            log_write.write(avg_info)
        draw_performance_barChart(self.n_sub, self.acc_best_run, 'Accuracy')
        draw_performance_barChart(self.n_sub, self.kappa_best_run, 'Kappa')
        draw_performance_barChart(self.n_sub, self.f1_best_run, 'F1 Score')
        draw_confusion_matrix(self.cf_matrix.mean(axis=0), 'All', self.results_path)




class EEGExperiment:
    def __init__(self, dataset_name='BCI2a', model_name='GCWNet', results_dir="Test_results"):
        self.dataset_name = dataset_name
        self.model_name = model_name
        self.dataset_conf = self.configure_dataset()
        self.results_path = os.path.join(os.getcwd(), results_dir)
        os.makedirs(self.results_path, exist_ok=True)
        self.train_conf = {
            'batch_size': 64,
            'epochs': 500,
            'patience': 450,
            'lr': 0.000090,
            'LearnCurves': False,
            'n_train': 10,
            'model': self.model_name
        }
        self.model = self.get_model()

    def configure_dataset(self):
        dataset_configs = {
            'BCI2a': {
                'in_samples': 1125,
                'n_channels': 22,
                'n_sub': 9,
                'n_classes': 4,
                'classes_labels': ['Left hand', 'Right hand', 'Foot', 'Tongue'],
                'data_path': '/learn/GCWNet/BCICIV_2a_gdf' # data_path = '/root1/project/BCICIV_2a_gdf/'
            },
            'HGD': {
                'in_samples': 1125,
                'n_channels': 44,
                'n_sub': 14,
                'n_classes': 4,
                'classes_labels': ['Right Hand', 'Left Hand', 'Rest', 'Feet'],
                'data_path': 'D:/Python/eegdata/high-gamma-dataset-master/data/'
            },
            'BCI2b': {
                'in_samples': 1000,
                'n_channels': 3,
                'n_sub': 9,
                'n_classes': 2,
                'classes_labels': ['Right Hand', 'Left Hand'],
                'data_path': 'D:/Python/eegdata/BCICIV_2b_mat/'
            }
        }
        if self.dataset_name not in dataset_configs:
            raise ValueError(f"Dataset '{self.dataset_name}' is not supported!")
        conf = dataset_configs[self.dataset_name]
        conf.update({
            'isStandard': True,
            'LOSO': False,
            'datatype': self.dataset_name
        })
        return conf

    def get_model(self):
        n_classes = self.dataset_conf.get('n_classes')
        n_channels = self.dataset_conf.get('n_channels')
        in_samples = self.dataset_conf.get('in_samples')
        if self.model_name == 'GCWNet':
            model = GCWNet(n_classes=n_classes, in_chans=n_channels, in_samples=in_samples, in_filters=1, out_channels=22, groups=2, dropout=0.3,
                 C_filters=32, T_filters=32, head=4, depth=14)
        else:
            raise ValueError(f"Model '{self.model_name}' is not supported!")
        return model.cuda()

    def train_test_model(self):
        print(f"🚀 Training model {self.model_name}, dataset {self.dataset_name} ...")
        trainer = Trainer_test(self.dataset_conf, self.train_conf, self.results_path, self)
        trainer.train()

    def load_test(self):
        print(f"📊 Evaluating model {self.model_name}, dataset {self.dataset_name} ...")
        evaluator = Test_results(self.model, self.dataset_conf, self.results_path)
        evaluator.run_evaluation()

    def run_experiment(self):
        self.train_test_model()
        self.load_test()
        
if __name__ == "__main__":
    experiment = EEGExperiment(dataset_name='BCI2a', model_name='GCWNet')
    experiment.run_experiment()