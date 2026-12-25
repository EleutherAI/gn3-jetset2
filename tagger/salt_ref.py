from pathlib import Path
import salt
from salt.utils.cli import SaltCLI
from salt.modelwrapper import ModelWrapper
from salt.data.datamodules import SaltDataModule
from salt.data.datasets import SaltDataset

CFG = Path(__file__).resolve().parents[1] / "configs/salt/GN3EPCLV01_jetset2.yaml"


class _CLI(SaltCLI):
    def add_arguments_to_parser(self, parser):
        super().add_arguments_to_parser(parser)
        parser.add_argument("--ckpt_path", default=None)


def build(config=CFG, overrides=(), out=Path(__file__).resolve().parents[1] / "runs/dev/saltref"):
    base = Path(salt.__file__).parent / "configs/base.yaml"
    cli = _CLI(model_class=ModelWrapper, datamodule_class=SaltDataModule, save_config_callback=None, run=False,
               parser_kwargs={"default_env": True, "default_config_files": [str(base)]},
               args=["--config", str(config), "--force", "--log_suffix", "ref", "--trainer.accelerator=cpu",
                     f"--trainer.default_root_dir={out}", f"--trainer.logger.init_args.save_dir={out}/log", *overrides])
    cli.datamodule.trainer = cli.trainer
    cli.model.trainer = cli.trainer
    return cli


def dataset(cli, filename):
    return SaltDataset(filename=filename, num=-1, stage="fit", vds_path=None, **cli.datamodule.kwargs)
