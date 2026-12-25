from lightning.pytorch.loggers import CSVLogger


# Salt reads Comet-style url and log_asset attributes on logger.experiment, so this wrapper supplies them for local CSV logging.
class _Exp:
    url = ""

    def __init__(self, writer):
        self._w = writer

    def log_asset(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return getattr(self._w, name)


class CSVLoggerCompat(CSVLogger):
    def __init__(self, save_dir, experiment_name=None, online=None, name=None, flush_logs_every_n_steps=50, **kwargs):
        super().__init__(save_dir=save_dir, name="", version="", flush_logs_every_n_steps=flush_logs_every_n_steps)

    @property
    def experiment(self):
        return _Exp(super().experiment)
