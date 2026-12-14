class EarlyStopper:
    def __init__(self, patience):
        self.patience = patience
        self.losses = []
        self.best_loss = None
        self.impatience_level = 0
        self.patience_hit = False
        self.should_stop = False

    def earlystop(self, loss, reset=False):
        if reset:
            self.impatience_level = 0
            self.patience_hit = False
            self.should_stop = False
        if self.best_loss is None:
            self.best_loss = loss
        elif loss < self.best_loss:
            self.best_loss = loss
            self.impatience_level = 0
            self.patience_hit = False
        else:
            self.patience_hit = True
            if self.impatience_level < self.patience:
                self.impatience_level += 1
            else:
                self.should_stop = True
        return self.should_stop, self.patience_hit
