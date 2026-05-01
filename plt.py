import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.manifold import TSNE


def draw_confusion_matrix(cf_matrix, sub, results_path):
    # Display labels for the confusion matrix
    display_labels = ['Left hand', 'Right hand', 'Foot', 'Tongue']
    disp = ConfusionMatrixDisplay(confusion_matrix=cf_matrix, display_labels=display_labels)
    # Plot the confusion matrix with plasma colormap
    disp.plot(cmap=plt.cm.plasma)
    # Set the title of the confusion matrix plot
    plt.title('Confusion Matrix of Subject: ' + str(sub))
    # Save the plot as a PNG file in the results path
    plt.savefig(results_path + '/subject_' + str(sub) + '.png')
    # Show the plot
    plt.show()


def draw_performance_barChart(num_sub, metric, label):
    # Create a bar chart for performance metrics
    plt.figure()
    plt.bar(range(1, num_sub + 1), metric)
    # Set the labels for the y and x axes
    plt.ylabel(label)
    plt.xlabel("Subject")
    # Set the title of the bar chart
    plt.title('Model ' + label + ' per subject')
    # Set the y-axis limit to be between 0 and 1
    plt.ylim([0, 1])
    # Show the bar chart
    plt.show()


def plot_tsne_visualization(best_features, best_labels):
    # Concatenate all feature arrays and label arrays
    all_features_test = np.concatenate(best_features, axis=0)
    all_labels = np.concatenate(best_labels, axis=0)

    # Apply t-SNE to reduce dimensions to 2
    tsne = TSNE(n_components=2, random_state=42)
    tsne_result = tsne.fit_transform(all_features_test)

    # Define colors for the different classes
    colors = ['deeppink', 'orange', 'royalblue', 'limegreen']

    # Plot t-SNE visualization
    plt.figure(figsize=(10, 8))
    class_names = {
        0: 'Left Hand',
        1: 'Right Hand',
        2: 'Foot',
        3: 'Tongue'
    }
    # Plot the points for each class
    for i in range(4):  # Assuming there are four classes
        plt.scatter(tsne_result[all_labels == i, 0],
                    tsne_result[all_labels == i, 1],
                    label=class_names[i],
                    color=colors[i])
    # Add grid lines and labels to the plot
    plt.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.xlabel('feature 1')
    plt.ylabel('feature 2')
    # Display the legend for the plot
    plt.legend(fontsize=18, markerscale=1.5, loc='best')
    # Show the plot
    plt.show()


def draw_learning_curves(history):
    """Plot the learning curves for training accuracy and loss"""
    plt.figure(figsize=(12, 5))
    # Plot the training and validation accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'], label='Train Accuracy')
    plt.plot(history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    # Plot the training and validation loss
    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    # Adjust layout for better readability
    plt.tight_layout()
    # Show the learning curves
    plt.show()
