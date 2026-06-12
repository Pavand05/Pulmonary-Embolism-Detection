import matplotlib.pyplot as plt

plt.rc('mathtext', fontset='cm')

def save_formula(formula, filename, figsize=(8, 2)):
    fig = plt.figure(figsize=figsize, facecolor='white')
    fig.text(0.5, 0.5, f"${formula}$", fontsize=24, ha='center', va='center')
    plt.axis('off')
    plt.savefig(filename, bbox_inches='tight', dpi=300, facecolor='white')
    plt.close()

try:
    # Eq 1
    save_formula(r"Dice(P, T) = 1 - \frac{2 \sum (P(x,y) \cdot T(x,y)) + \epsilon}{\sum P(x,y) + \sum T(x,y) + \epsilon}", "equation_1_dice.png", (8, 2))

    # Eq 2
    save_formula(r"\mathcal{L}_{Total} = \alpha \cdot BCE_{weighted}(P, T) + \beta \cdot Dice(P, T)", "equation_2_loss.png", (8, 1.5))

    # Eq 3 (Simplified for Matplotlib mathtext)
    eq3_1 = r"M(x,y) = 1 \quad if \quad P(x,y) > \theta \quad else \quad 0"
    eq3_2 = r"Decision = PE\_Detected \quad if \quad \sum M(x,y) > \tau \quad else \quad Normal"
    
    # Save eq 3_1
    save_formula(eq3_1, "equation_3_mask.png", (8, 1.5))
    # Save eq 3_2
    save_formula(eq3_2, "equation_4_decision.png", (8, 1.5))

    print("Formulas generated successfully!")
except Exception as e:
    print(f"Error: {e}")
