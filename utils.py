import math


def get_lr(lr,total_epoch,current_epoch,current_batch_idx=None,train_dataloader=None,flag='fixed'):
    if flag == 'fixed':
        return lr
    elif flag == 'half_decay':
        lr_adjusted = lr * (0.5 ** (current_epoch // 1))
        return lr_adjusted

    elif flag == 'cos_decay':
        warmup_steps = total_epoch * len(train_dataloader) * 0.05
        current_step = current_epoch * len(train_dataloader) + current_batch_idx
        if current_step <= warmup_steps:
            lr_adjusted = lr * current_step / warmup_steps
        else:
            progress = (current_step - warmup_steps) / (total_epoch * len(train_dataloader) - warmup_steps)
            lr_adjusted = lr * 0.5*(1 + math.cos(math.pi * progress))
        return lr_adjusted

    else:
        raise KeyError(f'Unsupported lr flag: {flag}')


class EarlyStopping:
    def __init__(self,patience,min_delta):
        self.best_score = None
        self.best_score_model_epoch = 0
        self.counter = 0
        self.patience = patience
        self.min_delta = min_delta
        self.flag = False  #save model flag

    def update(self,val_loss,epoch):    #return --> whether to save the model
        if self.best_score is None:
            self.best_score = val_loss
            self.best_score_model_epoch = epoch
            return True
        else:
            if val_loss >= self.best_score - self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.flag = True
                    self._show_model_info()
                return False

            else:
                self.best_score = val_loss
                self.best_score_model_epoch = epoch
                self.counter = 0
                return True

    def _show_model_info(self):
        print(f"\nNo improvement for {self.patience} epochs. Training stopped, total training epochs: {self.best_score_model_epoch+1}")






