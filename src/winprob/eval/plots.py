import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve


def plot_reliability(y_true, y_prob, n_bins=10, save_path=None):
    prob_true,prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)

    plt.figure()
    plt.plot(prob_pred, prob_true, marker='o', label='Model')
    plt.plot([0, 1], [0, 1], linestyle='--', label='Perfectly calibrated')
    plt.xlabel('Predicted Probability')
    plt.ylabel('True frequency')
    plt.legend()
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()

