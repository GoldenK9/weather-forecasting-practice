from model import Model
from clean_data import Preprocessing
from data_loader import WeatherDataset
from utils import get_lr, EarlyStopping
import torch
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import time
import re
import os
import random
import json
import math


class Informer:
    def __init__(self,config):

        self.seed = config._seed

        self.config = config
        self.device = config.device

        self.batch_size = config.batch_size
        self.enc_len = config.enc_len
        self.pred_len = config.pred_len

        self.model = Model(config).to(self.device)
        self.preprocessor = Preprocessing(config)

        self.train_data, self.val_data, self.test_data = self.preprocessor.train_val_test_split(self.preprocessor.read_dataset())

        (self.train_data_normalized,
         self.train_label_normalized,
         self.data_scaler_dict,
         self.target_data_scaler_dict) = self.preprocessor.load_data(self.train_data,flag='train',return_scaler_dict=None)

        self.dataset = WeatherDataset(config,self.train_data_normalized,self.train_label_normalized)
        self.total_train_steps = self.dataset.sample_num
        self.steps_per_epoch = math.ceil(self.total_train_steps / self.batch_size)

        self.early_stopping_counter = EarlyStopping(config.patience,config.min_delta)

    #training
        self.lr = config.lr
        self.lr_flag = config.lr_flag
        self.max_epochs = config.max_epochs
        self.train_loss_show_step = config.train_loss_show_step
        self.dropout = config.dropout

        self.loss_fn = config.loss_fn

    #traning - early stopping
        self.patience = config.patience
        self.min_delta = config.min_delta

    #optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(),lr=self.lr)

    #Checkpoint_path
        self.Checkpoint_folder_path = None

    #testing
        self.test_loss = 0
        self.test_metrics = {}
        self._sample_timestamps = None

    #test_graph_folder_path
        self.graph_folder_path = None


    def _show_info(self,dataset=None,dataloader=None):
        print("-" * 20)

        print(f"using device: {self.device}")
        print(f"batch size: {self.batch_size} ")
        if dataloader is not None and dataset is not None:
            print(f"number of batches: {len(dataloader)}")
            print('dropped samples: 0')
            print(f"max epochs: {self.max_epochs}")
            print(f"dropout rate: {self.dropout}")
            print(f'learning rate: {self.lr}')

        print("-" * 20)

    def _initialize_dataloader(self,flag,scaler_dict=None,target_scaler_dict=None):
        if flag in ['train','val','test']:
            data = getattr(self,f"{flag}_data")
            data_normalized, label_normalized = self.preprocessor.load_data(data,
                                                                            flag,
                                                                            scaler_dict=scaler_dict,
                                                                            target_scaler_dict=target_scaler_dict,
                                                                            return_scaler_dict=False)
        else:
            raise KeyError('Unsupported flag')
        dataset = WeatherDataset(self.config,data_normalized,label_normalized)
        dataloader = DataLoader(dataset,self.batch_size,shuffle=False,drop_last=False)

        return dataloader

    def _save_model(self,epoch):
        saved_model_path = os.path.join(self.Checkpoint_folder_path,f'epoch{epoch}_state_dict.pth')
        torch.save(self.model.state_dict(),saved_model_path)

    def _create_Checkpoint_folder(self):
        folder_name = f'encl{self.enc_len}_decl{self.config.seq_len + self.pred_len}_predl{self.pred_len}_{time.time_ns()}'
        folder_path = os.path.join(self.config.Checkpoint_root_path, folder_name)
        self.Checkpoint_folder_path = folder_path
        os.makedirs(folder_path,exist_ok=True)

    def _log_model_info(self):
        file_path = os.path.join(self.Checkpoint_folder_path,'model_info.txt')
        with open(file_path, mode='w') as file:
            for key,value in self.config.__dict__.items():
                file.write(f'{key}={value}\n')
            file.write('-'*10+'\n')
            file.write(f'best_score_model_epoch={self.early_stopping_counter.best_score_model_epoch}\n')
            best_model_path = os.path.join(self.Checkpoint_folder_path,f'epoch{self.early_stopping_counter.best_score_model_epoch}_state_dict.pth')
            file.write(f'best_model_path={best_model_path}\n')
            file.write(f'val_loss={self.early_stopping_counter.best_score}\n')
            file.write(f'test_loss={self.test_loss}')
        with open(os.path.join(self.Checkpoint_folder_path, 'test_metrics.json'), 'w') as file:
            json.dump(self.test_metrics, file, indent=2, allow_nan=False)

    def _create_graph_folder(self):
        folder_name = f'epoch{self.early_stopping_counter.best_score_model_epoch}_graph'
        folder_path = os.path.join(self.Checkpoint_folder_path, folder_name)
        self.graph_folder_path = folder_path
        os.makedirs(folder_path,exist_ok=True)

    def train_model(self):
        print('Start Training:')
        self._create_Checkpoint_folder()
        train_dataloader = self._initialize_dataloader(flag='train')
        self._show_info(dataset=self.dataset,dataloader=train_dataloader)
        self.model.train()
        self.optimizer.zero_grad()
        epoch_val_loss_dict = dict()
        epoch_train_loss_dict = dict()
        train_loss_dict = dict()
        total_step = 0
        print('initial validation loss')
        self._val_model()
        for epoch in range(self.max_epochs):
            t0 = time.time()
            train_loss_per_epoch = 0
            for batch_idx, (batch_enc_input,batch_dec_input, batch_labels) in enumerate(train_dataloader):
                batch_enc_input = batch_enc_input.to(self.device)
                batch_dec_input = batch_dec_input.to(self.device)
                batch_labels = batch_labels.to(self.device)
                output = self.model(batch_enc_input,batch_dec_input)
                #print(f'output shape:{output[:, -self.pred_len:, :].shape,batch_labels[:,:,-1].unsqueeze(dim=-1).shape}')
                loss = self.loss_fn(output[:, -self.pred_len:, :], batch_labels[:,:,-1].unsqueeze(dim=-1))
                loss.backward()
                lr = get_lr(self.lr,self.max_epochs,epoch,batch_idx,train_dataloader,flag=self.lr_flag)
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = lr
                self.optimizer.step()
                self.optimizer.zero_grad()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                total_step += 1
                train_loss_per_epoch += loss.item() * len(batch_enc_input)
                if (total_step-1) % self.train_loss_show_step == 0:
                    train_loss_dict[f"epoch_{epoch}_batch_idx_{batch_idx}"] = loss.item()
                    #print(f"\tepoch:{epoch} batch_idx:{batch_idx},train loss:{loss.item():.6f},lr:{lr}")  #print training loss
            t1 = time.time()
            print(f"epoch:{epoch}, time taken:{t1-t0:.4}s, learning rate:{lr}")
            average_train_loss = train_loss_per_epoch / self.total_train_steps
            print(f'  ----average train loss:{average_train_loss:.6}')
            epoch_train_loss_dict[f"epoch_{epoch}"] = average_train_loss
            epoch_val_loss = self._val_model()
            epoch_val_loss_dict[f"epoch_{epoch}"] = epoch_val_loss

            save_model_flag = self.early_stopping_counter.update(epoch_val_loss,epoch)
            #print(self.early_stopping_counter.counter)
            #print(self.early_stopping_counter.flag)
            if save_model_flag:
                self._save_model(epoch)
            if self.early_stopping_counter.flag:
                break

        else:
            print(f"{self.max_epochs} epochs of training completed.")

        print(f'\nbest model: epoch{self.early_stopping_counter.best_score_model_epoch}_state_dict.pth')

        self.test_loss = self._test_model()
        print(f'---validation loss: {self.early_stopping_counter.best_score:.6f} | test loss: {self.test_loss:.6f}')
        print('Test metrics:', json.dumps(self.test_metrics, indent=2))

        self._log_model_info()

        self._create_graph_folder()

        return  {'epoch_train_loss':epoch_train_loss_dict,
                 'epoch_val_loss':epoch_val_loss_dict,
                 'train_loss':train_loss_dict}

    def _val_model(self):
        val_dataloader = self._initialize_dataloader(flag='val', scaler_dict=self.data_scaler_dict,target_scaler_dict=self.target_data_scaler_dict)
        average_total_loss = self._evaluate(val_dataloader)['mse_standardized']
        print(f"  ----validation loss: {average_total_loss:.6f}")

        return average_total_loss

    def _test_model(self) :
        test_dataloader = self._initialize_dataloader(flag='test',scaler_dict=self.data_scaler_dict,target_scaler_dict=self.target_data_scaler_dict)
        tested_model = f'epoch{self.early_stopping_counter.best_score_model_epoch}_state_dict.pth'
        tested_model_path = os.path.join(self.Checkpoint_folder_path,tested_model)
        self.load_model(tested_model_path)
        self.test_metrics = self._evaluate(test_dataloader)
        return self.test_metrics['mse_standardized']

    def _evaluate(self, dataloader):
        was_training = self.model.training
        self.model.eval()
        squared_error = absolute_error = baseline_squared = baseline_absolute = 0.0
        count = 0
        with torch.inference_mode():
            for enc, dec, labels in dataloader:
                enc, dec, labels = enc.to(self.device), dec.to(self.device), labels.to(self.device)
                prediction = self.model(enc, dec)[:, -self.pred_len:, :]
                target = labels[:, :, -1:]
                error = prediction - target
                baseline_error = enc[:, -1:, -1:] - target
                squared_error += error.square().sum().item()
                absolute_error += error.abs().sum().item()
                baseline_squared += baseline_error.square().sum().item()
                baseline_absolute += baseline_error.abs().sum().item()
                count += target.numel()
        self.model.train(was_training)
        std = self.target_data_scaler_dict['target_data_std']
        return {'mse_standardized': squared_error / count,
                'rmse_celsius': math.sqrt(squared_error / count) * std,
                'mae_celsius': absolute_error / count * std,
                'persistence_rmse_celsius': math.sqrt(baseline_squared / count) * std,
                'persistence_mae_celsius': baseline_absolute / count * std,
                'forecast_values': count}

    def _cal_steps(self,string):
        lst = list(map(int, re.findall(r'\d+', string))) # batch; batch_idx

        if len(lst) == 1:
            return lst[0]
        else:
            steps = lst[0] * self.steps_per_epoch + lst[1] + 1
            return steps

    def clean_data_for_plt(self,loss_dict):
        loss_x = list(map(self._cal_steps, list(loss_dict.keys())))
        loss_y = list(loss_dict.values())
        return loss_x, loss_y

    def draw_loss(self,epoch_train_loss_dict,epoch_val_loss_dict,train_loss_dict=None):

        plt.style.use('seaborn-v0_8-whitegrid')
        fig,ax = plt.subplots(1,1,figsize=(10,8))

        epoch_train_loss_x, epoch_train_loss_y = self.clean_data_for_plt(epoch_train_loss_dict)

        epoch_val_loss_x, epoch_val_loss_y = self.clean_data_for_plt(epoch_val_loss_dict)
        epoch_val_loss_x_steps = list(
            map(lambda x: (x + 1) * self.steps_per_epoch, epoch_val_loss_x))

        if train_loss_dict is not None:
            train_loss_x, train_loss_y = self.clean_data_for_plt(train_loss_dict)
            ax.plot(train_loss_x,train_loss_y,c='red',lw=0.5,label=f'train loss for {self.train_loss_show_step} batches')

        ax.plot(epoch_val_loss_x_steps,epoch_val_loss_y,c='blue',lw=1.5,label='val loss')
        ax.plot(epoch_val_loss_x_steps,epoch_train_loss_y,c='purple',lw=1.5,label='train loss')

        ax_epoch = ax.twiny()
        ax_epoch.set_xlim(ax.get_xlim())
        ax_epoch.set_xticks(epoch_val_loss_x_steps)
        x_label_epoch = list(map(lambda x: f"epoch {x}", epoch_val_loss_x))
        ax_epoch.set_xticklabels(x_label_epoch,)
        ax_epoch.tick_params(axis='x', rotation=45)

        ax.set_xlabel('Training Steps')
        ax_epoch.set_xlabel('Epoch')
        ax.set_ylabel('Loss Value')
        ax.legend()

        fig.suptitle(f'Training & Validation Loss Curve : {self.steps_per_epoch} batches per epoch')
        plt.tight_layout()
        pic_path = os.path.join(self.Checkpoint_folder_path,'loss_curve.png')
        plt.savefig(pic_path,dpi=300)
        if self.config.show_plots:
            plt.show()

        plt.close(fig)

    def draw_pred_temp(self,y,pred_y):
        '''

        :param y: full y , shape: [enc_len + pred_len , number of time features + target feature]
        :param pred_y:
        :return:
        '''

        #time_label
        if self._sample_timestamps is None:
            raise ValueError('Call inference() before drawing the forecast.')
        time_lst_y = self._sample_timestamps.to_numpy()
        #print(time_lst_y)
        y = y.squeeze(dim=0)[:,-1].cpu().numpy().reshape(-1,1)
        pred_y = pred_y.squeeze(dim=0)[:,-1].cpu().numpy().reshape(-1,1)
        #print(y.shape,pred_y.shape)
        #print(f'before_y,{y}')
        #print(f'beforepred_y,{pred_y}')
        y = self.preprocessor.inverse_normalization(y,self.target_data_scaler_dict).squeeze(axis=-1)
        pred_y = self.preprocessor.inverse_normalization(pred_y,self.target_data_scaler_dict).squeeze(axis=-1)
        #print(f'after_y,{y}')
        #print(f'pred_y{pred_y}')
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        ax.plot(time_lst_y,y,c='red',marker='o',label='Actual temperature')
        ax.plot(time_lst_y,np.concatenate((y[:self.enc_len],pred_y)),c='blue',marker='o',label='Predicted temperature')
        ax.plot(time_lst_y[:self.enc_len],y[:self.enc_len],c='black',marker='o',label='Historical data')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())

        ax.set_xlabel('Time in [month-day hour:minute] ')
        ax.set_ylabel('Temperature (C)')
        ax.tick_params(axis='x', rotation=45)

        ax.legend()

        fig.suptitle(f'Actual vs. Predicted Temperature Curves (10-Minute Intervals) - Sample Index: {self.sample_idx}')
        plt.tight_layout()
        if self.graph_folder_path is None:
            self.graph_folder_path = os.path.join(self.Checkpoint_folder_path, 'predictions')
            os.makedirs(self.graph_folder_path, exist_ok=True)
        pic_path = os.path.join(self.graph_folder_path,f'pred_temp_curve_idx{self.sample_idx}.png')
        plt.savefig(pic_path,dpi=300)
        if self.config.show_plots:
            plt.show()

        plt.close(fig)

    def load_model(self,path):
        self.model.load_state_dict(torch.load(path,map_location=self.device,weights_only=True))
        self.Checkpoint_folder_path = os.path.dirname(os.path.abspath(path))

    def _get_test_sample(self,config,flag=True):
        test_data_normalized, test_label_normalized = self.preprocessor.load_data(self.test_data,flag='test',scaler_dict=self.data_scaler_dict,target_scaler_dict=self.target_data_scaler_dict)

        test_dataset = WeatherDataset(config,test_data_normalized,test_label_normalized)
        #sample_idx = random.randint(0, test_label_normalized.shape[0]-self.enc_len-self.pred_len)
        sample_idx = config.sample_idx if flag else random.randrange(len(test_dataset))
        self.sample_idx = sample_idx
        sample_enc, sample_dec, sample_target = test_dataset.__getitem__(sample_idx)
        start = sample_idx * config.sliding_window_stride
        self._sample_timestamps = self.test_data['date'].iloc[start:start + self.enc_len + self.pred_len]
        print(f'sample_idx: {sample_idx}')
        #print(test_label_normalized.shape)
        #print(f'dataset.shape{test_dataset.target_data.shape}')
        #print(f'simple index{sample_idx}')
        enc_part_target = torch.tensor(test_dataset.target_data[sample_idx*config.sliding_window_stride : sample_idx*config.sliding_window_stride+config.enc_len , : ],dtype=torch.float32)
        #print(enc_part_target.shape)
        sample_enc = sample_enc.unsqueeze(dim=0).to(self.device)
        sample_dec = sample_dec.unsqueeze(dim=0).to(self.device)
        sample_target = torch.cat((enc_part_target,sample_target),dim=0).unsqueeze(dim=0).to(self.device)

        return sample_enc,sample_dec,sample_target

    def inference(self,sample_fixed):

        sample_enc,sample_dec,sample_target = self._get_test_sample(self.config,flag=sample_fixed)
        self.model.eval()
        with torch.inference_mode():
            inference_output = self.model(sample_enc, sample_dec)[:, -self.pred_len:, :][0,:,:]
        #print(f'inference shape;{inference_output.shape}')

        return sample_enc,sample_dec,sample_target,inference_output

