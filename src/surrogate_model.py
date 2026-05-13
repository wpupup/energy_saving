"""
神经网络代理模型
用 PyTorch 训练 MLP 网络替代 TRNSYS 仿真
包含独立测试集
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    VAR_NAMES, SURROGATE_MODEL, SURROGATE_INPUTS, SURROGATE_OUTPUTS,
    DATASET_DIR, MODEL_DIR, RESULT_DIR, ensure_dirs,
)


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.15),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        return self.act(self.net(x) + x)


class SurrogateMLP(nn.Module):
    """多层感知机代理模型（含残差连接）"""

    def __init__(self, input_dim, hidden_layers, output_dim):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_dim, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(0.15))
            prev_dim = hidden_size
        layers.append(ResidualBlock(prev_dim))
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class SurrogateTrainer:
    """代理模型训练器"""

    def __init__(self, logger=None):
        import logging
        self.config = SURROGATE_MODEL
        self.model = None
        self.models = []  # 集成模型列表
        self.input_scaler = StandardScaler()
        self.output_scaler = StandardScaler()
        self.input_dim = len(SURROGATE_INPUTS)
        self.output_dim = len(SURROGATE_OUTPUTS)
        self.log = logger or logging.getLogger("surrogate")
        self._raw_X = None
        self._raw_Y = None
        self._indices = None

    def prepare_data(self, df, logger=None):
        """准备训练数据，划分训练/验证/测试集"""
        if df.empty:
            raise ValueError("数据集为空")

        if "status" in df.columns:
            df = df[df["status"] == "success"].copy()

        if len(df) < 10:
            raise ValueError(f"有效数据不足 ({len(df)} 条)，至少需要 10 条")

        missing_inputs = [c for c in SURROGATE_INPUTS if c not in df.columns]
        missing_outputs = [c for c in SURROGATE_OUTPUTS if c not in df.columns]
        if missing_inputs:
            raise ValueError(f"缺少输入列: {missing_inputs}")
        if missing_outputs:
            raise ValueError(f"缺少输出列: {missing_outputs}")

        X = df[SURROGATE_INPUTS].values.astype(np.float64)
        Y = df[SURROGATE_OUTPUTS].values.astype(np.float64)

        valid_mask = ~(np.isnan(Y).any(axis=1) | np.isinf(Y).any(axis=1))
        X = X[valid_mask]
        Y = Y[valid_mask]
        self.log.info("有效样本数: %d", len(X))

        # 归一化
        self.input_scaler.fit(X)
        self.output_scaler.fit(Y)
        X_scaled = self.input_scaler.transform(X)
        Y_scaled = self.output_scaler.transform(Y)

        # 三分拆分：train / val / test
        n = len(X_scaled)
        train_ratio = self.config["train_ratio"]
        val_ratio = self.config["val_ratio"]

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        indices = np.random.RandomState(42).permutation(n)

        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]

        self.X_train = torch.FloatTensor(X_scaled[train_idx])
        self.Y_train = torch.FloatTensor(Y_scaled[train_idx])
        self.X_val = torch.FloatTensor(X_scaled[val_idx])
        self.Y_val = torch.FloatTensor(Y_scaled[val_idx])
        self.X_test = torch.FloatTensor(X_scaled[test_idx])
        self.Y_test = torch.FloatTensor(Y_scaled[test_idx])

        self._raw_X = X
        self._raw_Y = Y
        self._indices = (train_idx, val_idx, test_idx)

        self.log.info("训练集: %d, 验证集: %d, 测试集: %d", len(self.X_train), len(self.X_val), len(self.X_test))

    def build_model(self):
        self.model = SurrogateMLP(
            input_dim=self.input_dim,
            hidden_layers=self.config["hidden_layers"],
            output_dim=self.output_dim,
        )
        return self.model

    def train(self):
        if self.model is None:
            self.build_model()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.log.info("训练设备: %s", device)

        self.model = self.model.to(device)
        optimizer = optim.AdamW(self.model.parameters(), lr=self.config["learning_rate"],
                                weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=50, T_mult=2,
        )
        criterion_mse = nn.MSELoss()
        criterion_huber = nn.HuberLoss(delta=1.0)

        X_train = self.X_train.to(device)
        Y_train = self.Y_train.to(device)
        X_val = self.X_val.to(device)
        Y_val = self.Y_val.to(device)

        train_loader = DataLoader(
            TensorDataset(X_train, Y_train),
            batch_size=self.config["batch_size"],
            shuffle=True,
        )

        epochs = self.config["epochs"]
        patience = self.config["early_stopping_patience"]

        best_val_loss = float("inf")
        best_state_dict = None
        patience_counter = 0

        history = {"train_loss": [], "val_loss": []}

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            for batch_X, batch_Y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = 0.7 * criterion_mse(outputs, batch_Y) + 0.3 * criterion_huber(outputs, batch_Y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item() * len(batch_X)

            train_loss /= len(X_train)
            scheduler.step()

            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val)
                val_loss = (0.7 * criterion_mse(val_outputs, Y_val)
                            + 0.3 * criterion_huber(val_outputs, Y_val)).item()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state_dict = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if (epoch + 1) % 50 == 0:
                self.log.info("Epoch %d/%d - train_loss: %.6f, val_loss: %.6f", epoch+1, epochs, train_loss, val_loss)

            if patience_counter >= patience:
                self.log.info("早停: epoch %d, patience=%d", epoch+1, patience)
                break

        if best_state_dict:
            self.model.load_state_dict(best_state_dict)
        self.model = self.model.cpu()

        self.history = history
        return history

    def evaluate(self):
        """在独立测试集上评估模型（集成模型取平均预测）"""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        X_test = self.X_test.to(device)
        Y_test = self.Y_test.to(device)

        if self.models:
            all_preds = []
            with torch.no_grad():
                for m in self.models:
                    m = m.to(device)
                    m.eval()
                    Y_pred = m(X_test).cpu().numpy()
                    all_preds.append(Y_pred)
            Y_pred = np.mean(all_preds, axis=0)
        else:
            self.model.eval()
            self.model = self.model.to(device)
            with torch.no_grad():
                Y_pred = self.model(X_test).cpu().numpy()

        Y_true = Y_test.cpu().numpy()

        # 反归一化
        Y_pred_orig = self.output_scaler.inverse_transform(Y_pred)
        Y_true_orig = self.output_scaler.inverse_transform(Y_true)

        if self.models:
            for m in self.models:
                m = m.cpu()

        metrics = {}
        for i, name in enumerate(SURROGATE_OUTPUTS):
            y_true = Y_true_orig[:, i]
            y_pred = Y_pred_orig[:, i]

            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            r2 = 1 - ss_res / (ss_tot + 1e-10)
            rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
            mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-10))) * 100

            metrics[name] = {"R2": r2, "RMSE": rmse, "MAPE": mape}

        self.log.info("测试集评估结果:")
        for name, m in metrics.items():
            self.log.info("  %s: R^2=%.4f, RMSE=%.4f, MAPE=%.2f%%", name, m['R2'], m['RMSE'], m['MAPE'])

        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测（集成模型取平均，单模型直接预测）"""
        if self.models:
            return self._predict_ensemble(X)
        self.model.eval()
        X_scaled = self.input_scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled)
        with torch.no_grad():
            Y_scaled = self.model(X_tensor).numpy()
        return self.output_scaler.inverse_transform(Y_scaled)

    def _predict_ensemble(self, X: np.ndarray) -> np.ndarray:
        """集成模型预测：所有子模型预测取平均"""
        X_scaled = self.input_scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled)
        predictions = []
        with torch.no_grad():
            for m in self.models:
                m.eval()
                Y_scaled = m(X_tensor).numpy()
                predictions.append(self.output_scaler.inverse_transform(Y_scaled))
        return np.mean(predictions, axis=0)

    def train_ensemble(self, n_models=5):
        """训练集成模型：n_models 个不同初始化的子模型"""
        self.models = []
        self.histories = []
        best_val_loss_overall = float("inf")
        best_model_idx = 0

        for ensemble_idx in range(n_models):
            self.log.info("集成模型 [%d/%d] 训练中...", ensemble_idx + 1, n_models)

            model = SurrogateMLP(
                input_dim=self.input_dim,
                hidden_layers=self.config["hidden_layers"],
                output_dim=self.output_dim,
            )

            # 不同随机种子初始化
            seed = 100 + ensemble_idx * 37
            torch.manual_seed(seed)
            np.random.seed(seed)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)

            optimizer = optim.AdamW(model.parameters(), lr=self.config["learning_rate"],
                                    weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=50, T_mult=2,
            )
            criterion_mse = nn.MSELoss()
            criterion_huber = nn.HuberLoss(delta=1.0)

            X_train = self.X_train.to(device)
            Y_train = self.Y_train.to(device)
            X_val = self.X_val.to(device)
            Y_val = self.Y_val.to(device)

            train_loader = DataLoader(
                TensorDataset(X_train, Y_train),
                batch_size=self.config["batch_size"],
                shuffle=True,
            )

            epochs = self.config["epochs"]
            patience = self.config["early_stopping_patience"]
            best_val_loss = float("inf")
            best_state_dict = None
            patience_counter = 0
            history = {"train_loss": [], "val_loss": []}

            for epoch in range(epochs):
                model.train()
                train_loss = 0.0
                for batch_X, batch_Y in train_loader:
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = 0.7 * criterion_mse(outputs, batch_Y) + 0.3 * criterion_huber(outputs, batch_Y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    train_loss += loss.item() * len(batch_X)

                train_loss /= len(X_train)
                scheduler.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val)
                    val_loss = (0.7 * criterion_mse(val_outputs, Y_val)
                                + 0.3 * criterion_huber(val_outputs, Y_val)).item()

                history["train_loss"].append(train_loss)
                history["val_loss"].append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    break

            if best_state_dict:
                model.load_state_dict(best_state_dict)
            model = model.cpu()

            self.models.append(model)
            self.histories.append(history)

            self.log.info("  模型 %d: best_val_loss=%.6f, epochs=%d", ensemble_idx + 1, best_val_loss, len(history["train_loss"]))

            if best_val_loss < best_val_loss_overall:
                best_val_loss_overall = best_val_loss
                best_model_idx = ensemble_idx

        # 将最佳单模型设为默认 model（兼容单模型接口）
        self.model = self.models[best_model_idx]
        self.history = self.histories[best_model_idx]
        self.log.info("集成训练完成: %d 个模型, 最佳单模型索引=%d", n_models, best_model_idx)

    def save(self, model_dir: str):
        os.makedirs(model_dir, exist_ok=True)
        if self.models:
            torch.save(self.model.state_dict(), os.path.join(model_dir, "surrogate_model.pt"))
            for i, m in enumerate(self.models):
                torch.save(m.state_dict(), os.path.join(model_dir, f"ensemble_model_{i}.pt"))
            with open(os.path.join(model_dir, "ensemble_count.txt"), "w") as f:
                f.write(str(len(self.models)))
        else:
            torch.save(self.model.state_dict(), os.path.join(model_dir, "surrogate_model.pt"))
        joblib.dump(self.input_scaler, os.path.join(model_dir, "input_scaler.pkl"))
        joblib.dump(self.output_scaler, os.path.join(model_dir, "output_scaler.pkl"))
        self.log.info("模型已保存到 %s", model_dir)

    def load(self, model_dir: str):
        self.build_model()
        ensemble_count_path = os.path.join(model_dir, "ensemble_count.txt")
        if os.path.exists(ensemble_count_path):
            with open(ensemble_count_path, "r") as f:
                n_models = int(f.read().strip())
            self.models = []
            for i in range(n_models):
                m = SurrogateMLP(
                    input_dim=self.input_dim,
                    hidden_layers=self.config["hidden_layers"],
                    output_dim=self.output_dim,
                )
                m.load_state_dict(
                    torch.load(os.path.join(model_dir, f"ensemble_model_{i}.pt"), weights_only=True)
                )
                self.models.append(m)
            self.model = self.models[0]
            self.log.info("已从 %s 加载集成模型 (%d 个)", model_dir, n_models)
        else:
            self.model.load_state_dict(
                torch.load(os.path.join(model_dir, "surrogate_model.pt"), weights_only=True)
            )
            self.log.info("已从 %s 加载模型", model_dir)
        self.input_scaler = joblib.load(os.path.join(model_dir, "input_scaler.pkl"))
        self.output_scaler = joblib.load(os.path.join(model_dir, "output_scaler.pkl"))


def plot_training_history(history: dict, save_path: str):
    """绘制训练曲线"""
    plt.figure(figsize=(10, 6))
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("Training History")
    plt.legend()
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_predictions(trainer, save_path: str):
    """绘制每个输出的预测vs实际散点图（支持集成模型）"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X_test = trainer.X_test
    Y_test = trainer.Y_test

    if trainer.models:
        all_preds = []
        with torch.no_grad():
            for m in trainer.models:
                m.eval()
                Y_pred = m(X_test).numpy()
                all_preds.append(Y_pred)
        Y_pred = np.mean(all_preds, axis=0)
    else:
        trainer.model.eval()
        with torch.no_grad():
            Y_pred = trainer.model(X_test).numpy()
    Y_true = Y_test.numpy()

    Y_pred_orig = trainer.output_scaler.inverse_transform(Y_pred)
    Y_true_orig = trainer.output_scaler.inverse_transform(Y_true)

    n_outputs = len(SURROGATE_OUTPUTS)
    fig, axes = plt.subplots(1, n_outputs, figsize=(5 * n_outputs, 5))
    if n_outputs == 1:
        axes = [axes]

    for i, name in enumerate(SURROGATE_OUTPUTS):
        ax = axes[i]
        y_true = Y_true_orig[:, i]
        y_pred = Y_pred_orig[:, i]

        ax.scatter(y_true, y_pred, alpha=0.6, s=20, c="#2196F3", edgecolors="none")

        mn = min(y_true.min(), y_pred.min())
        mx = max(y_true.max(), y_pred.max())
        margin = (mx - mn) * 0.05
        ax.plot([mn - margin, mx + margin], [mn - margin, mx + margin],
                "r--", linewidth=1.5, label="y=x")

        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-10)
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

        ax.set_title(f"{name}\nR2={r2:.4f}  RMSE={rmse:.2f}", fontsize=10)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def generate_training_report(trainer, history, metrics, logger):
    """生成详细的训练报告"""
    report_path = os.path.join(RESULT_DIR, "training_report.txt")
    model_cfg = trainer.config

    is_ensemble = bool(trainer.models)
    n_ensemble = len(trainer.models) if is_ensemble else 0

    n_params = sum(p.numel() for p in (trainer.models[0] if is_ensemble else trainer.model).parameters())

    lines = []
    lines.append("=" * 70)
    lines.append("  代理模型训练报告")
    lines.append("=" * 70)
    lines.append("")

    # 1. 数据集信息
    lines.append("[1] 数据集信息")
    lines.append("-" * 40)
    lines.append("  输入变量 (%d): %s" % (len(SURROGATE_INPUTS), ", ".join(SURROGATE_INPUTS)))
    lines.append("  输出变量 (%d): %s" % (len(SURROGATE_OUTPUTS), ", ".join(SURROGATE_OUTPUTS)))
    lines.append("  训练集: %d, 验证集: %d, 测试集: %d" % (
        len(trainer.X_train), len(trainer.X_val), len(trainer.X_test)))
    lines.append("")

    # 2. 模型结构
    lines.append("[2] 模型结构")
    lines.append("-" * 40)
    if is_ensemble:
        lines.append("  类型: Ensemble ResidualMLP (集成多层感知机)")
        lines.append("  集成模型数量: %d" % n_ensemble)
        lines.append("  集成策略: 多模型预测取平均 (Bagging)")
    else:
        lines.append("  类型: ResidualMLP (多层感知机 + 残差块)")
    lines.append("  单模型隐藏层: %s" % str(model_cfg["hidden_layers"]))
    lines.append("  单模型参数量: %d" % n_params)
    if is_ensemble:
        lines.append("  集成总参数量: %d" % (n_params * n_ensemble))
    lines.append("  激活函数: LeakyReLU(0.2)")
    lines.append("  Dropout: 0.15")
    lines.append("  BatchNorm: 是")
    lines.append("")

    # 3. 训练参数
    lines.append("[3] 训练参数")
    lines.append("-" * 40)
    lines.append("  优化器: AdamW (weight_decay=1e-4)")
    lines.append("  学习率: %s" % model_cfg["learning_rate"])
    lines.append("  调度器: CosineAnnealingWarmRestarts (T_0=50, T_mult=2)")
    lines.append("  损失函数: 0.7*MSE + 0.3*Huber")
    lines.append("  梯度裁剪: max_norm=1.0")
    lines.append("  Batch Size: %d" % model_cfg["batch_size"])
    lines.append("  最大 Epoch: %d" % model_cfg["epochs"])
    lines.append("  早停 Patience: %d" % model_cfg["early_stopping_patience"])
    if is_ensemble:
        lines.append("  集成模型数: %d" % n_ensemble)
        for i, h in enumerate(trainer.histories):
            lines.append("    模型 %d: 训练 %d epochs, 最佳 val_loss=%.6f" % (
                i + 1, len(h["train_loss"]), min(h["val_loss"])))
    else:
        lines.append("  实际训练 Epoch: %d" % len(history["train_loss"]))
    lines.append("")

    # 4. 训练过程
    lines.append("[4] 训练过程")
    lines.append("-" * 40)
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    lines.append("  最佳单模型训练过程:")
    lines.append("  初始 train_loss: %.6f" % train_loss[0])
    lines.append("  最终 train_loss: %.6f" % train_loss[-1])
    lines.append("  最佳 val_loss:   %.6f (epoch %d)" % (
        min(val_loss), val_loss.index(min(val_loss)) + 1))
    lines.append("  最终 val_loss:   %.6f" % val_loss[-1])
    lines.append("")

    # 5. 测试集评估
    lines.append("[5] 测试集评估结果 (集成平均)")
    lines.append("-" * 40)
    lines.append("  %-25s  %8s  %12s  %8s" % ("指标", "R^2", "RMSE", "MAPE(%)"))
    lines.append("  " + "-" * 60)
    for name, m in metrics.items():
        lines.append("  %-25s  %8.4f  %12.4f  %8.2f" % (name, m["R2"], m["RMSE"], m["MAPE"]))
    lines.append("")

    # 6. 总评
    avg_r2 = np.mean([m["R2"] for m in metrics.values()])
    avg_mape = np.mean([m["MAPE"] for m in metrics.values()])
    lines.append("[6] 总评")
    lines.append("-" * 40)
    lines.append("  平均 R^2:   %.4f" % avg_r2)
    lines.append("  平均 MAPE:  %.2f%%" % avg_mape)
    if avg_r2 >= 0.9:
        lines.append("  评价: 优秀 - 模型预测精度高")
    elif avg_r2 >= 0.8:
        lines.append("  评价: 良好 - 模型可投入使用")
    elif avg_r2 >= 0.6:
        lines.append("  评价: 一般 - 建议增加数据量或调参")
    else:
        lines.append("  评价: 较差 - 需要重新设计模型")
    lines.append("")
    lines.append("=" * 70)

    report_text = "\n".join(lines)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    logger.info("训练报告已保存到 results/training_report.txt")

    for line in lines:
        logger.info(line)

    return report_text


def run_training(dataset_path: str = None, logger=None, n_ensemble=None) -> SurrogateTrainer:
    """执行代理模型训练（集成模式）"""
    import logging
    if logger is None:
        logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        logger = logging.getLogger("surrogate")

    if n_ensemble is None:
        n_ensemble = SURROGATE_MODEL.get("n_ensemble", 5)

    ensure_dirs()

    if dataset_path is None:
        dataset_path = os.path.join(DATASET_DIR, "full_dataset.csv")

    if not os.path.exists(dataset_path):
        logger.error("未找到数据集文件: %s", dataset_path)
        return None

    df = pd.read_csv(dataset_path, encoding="utf-8-sig")
    logger.info("数据集: %d 条记录", len(df))

    trainer = SurrogateTrainer(logger=logger)
    trainer.prepare_data(df)

    logger.info("开始集成模型训练: %d 个子模型", n_ensemble)
    trainer.train_ensemble(n_models=n_ensemble)

    metrics = trainer.evaluate()

    trainer.save(MODEL_DIR)

    # 绘制最佳单模型的训练曲线
    plot_training_history(trainer.history, os.path.join(RESULT_DIR, "training_history.png"))
    logger.info("训练曲线已保存到 results/training_history.png")

    # 绘制所有子模型的训练曲线对比
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    for i, h in enumerate(trainer.histories):
        ax.plot(h["val_loss"], label=f"Model {i+1} val_loss", alpha=0.7)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val Loss")
    ax.set_title("Ensemble Models - Validation Loss Comparison")
    ax.legend(fontsize=8)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    plt.savefig(os.path.join(RESULT_DIR, "ensemble_val_loss.png"), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("集成模型对比图已保存到 results/ensemble_val_loss.png")

    plot_predictions(trainer, os.path.join(RESULT_DIR, "prediction_scatter.png"))
    logger.info("预测散点图已保存到 results/prediction_scatter.png")

    generate_training_report(trainer, trainer.history, metrics, logger)

    return trainer


if __name__ == "__main__":
    run_training()
