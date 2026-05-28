import matplotlib.pyplot as plt

# Enable Matplotlib interactive mode for live plot updates
plt.ion()

def plot(scores, mean_scores):
    """
    Renders and updates a real-time training progress plot.
    """
    plt.clf()
    
    # Set premium aesthetic styling
    plt.title('AI Snake - Deep Q-Learning Training Progress', fontsize=12, fontweight='bold')
    plt.xlabel('Games Played', fontsize=10)
    plt.ylabel('Score', fontsize=10)
    
    # Plot real-time scores and rolling averages
    plt.plot(scores, color='#FF3366', linewidth=1.2, label='Game Score')  # Coral Red
    plt.plot(mean_scores, color='#00E5FF', linewidth=2.2, label='Running Mean') # Cyan Blue
    
    plt.ylim(ymin=0)
    
    # Print numerical labels for the latest values on the plot
    if len(scores) > 0:
        plt.text(len(scores) - 1, scores[-1], f" {scores[-1]}", color='#FF3366', fontweight='bold', va='bottom')
    if len(mean_scores) > 0:
        plt.text(len(mean_scores) - 1, mean_scores[-1], f" {mean_scores[-1]:.1f}", color='#00E5FF', fontweight='bold', va='top')
        
    plt.legend(loc='upper left')
    plt.grid(True, linestyle=':', alpha=0.6, color='#555555')
    
    # Adjust padding dynamically
    plt.tight_layout()
    
    plt.draw()
    plt.pause(0.001)
