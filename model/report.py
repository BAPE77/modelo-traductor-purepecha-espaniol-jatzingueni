import matplotlib.pyplot as plt
import numpy as np

def generate_final_report(epoch_results, train_accuracy, val_accuracy, examples, 
                         save_prefix="reporte_final"):

    print("\n" + "="*70)
    print("REPORTE FINAL DEL MODELO DE TRADUCCIÓN")
    print("="*70)
    
    # 1. Gráfica de pérdida durante entrenamiento
    plt.figure(figsize=(10, 4))
    
    epochs = [r['epoch'] for r in epoch_results]
    losses = [r['loss'] for r in epoch_results]
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, losses, 'b-', linewidth=2, marker='o', markersize=6)
    plt.xlabel('Época')
    plt.ylabel('Pérdida')
    plt.title('Pérdida durante el Entrenamiento')
    plt.grid(True, alpha=0.3)
    plt.xticks(epochs)
    
    # Agregar mejora porcentual
    if len(losses) > 1:
        improvement = ((losses[0] - losses[-1]) / losses[0]) * 100
        plt.annotate(f'Mejora: {improvement:.1f}%', 
                    xy=(0.5, 0.9), xycoords='axes fraction',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    # 2. Gráfica de comparación entrenamiento vs validación
    if train_accuracy is not None and val_accuracy is not None:
        plt.subplot(1, 2, 2)
        
        x = np.arange(2)
        width = 0.35
        
        plt.bar(x - width/2, [train_accuracy['token'], train_accuracy.get('sentence', 0)], 
                width, label='Entrenamiento', color='skyblue')
        plt.bar(x + width/2, [val_accuracy['token'], val_accuracy.get('sentence', 0)], 
                width, label='Validación', color='lightcoral')
        
        plt.xlabel('Tipo de Precisión')
        plt.ylabel('Precisión (%)')
        plt.title('Comparación Entrenamiento vs Validación')
        plt.xticks(x, ['Por Token', 'Por Frase'])
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        
        # Agregar valores
        for i, (train_val, val_val) in enumerate(zip([train_accuracy['token'], train_accuracy.get('sentence', 0)], 
                                                    [val_accuracy['token'], val_accuracy.get('sentence', 0)])):
            plt.text(i - width/2, train_val + 1, f'{train_val:.1f}%', ha='center', fontsize=9)
            plt.text(i + width/2, val_val + 1, f'{val_val:.1f}%', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_graficas.png", dpi=150)
    plt.show()
    
    # 3. Imprimir estadísticas
    print("\nESTADÍSTICAS DEL ENTRENAMIENTO:")
    print("-" * 40)
    print(f"Total de épocas: {len(epoch_results)}")
    print(f"Pérdida inicial: {losses[0]:.4f}")
    print(f"Pérdida final:   {losses[-1]:.4f}")
    
    if len(losses) > 1:
        reduction = losses[0] - losses[-1]
        reduction_pct = (reduction / losses[0]) * 100
        print(f"Reducción:       {reduction:.4f} ({reduction_pct:.1f}%)")
    
    if train_accuracy:
        print(f"\nPRECISIÓN EN ENTRENAMIENTO:")
        print(f"  Por token:   {train_accuracy['token']:.1f}%")
        if 'sentence' in train_accuracy:
            print(f"  Por frase:   {train_accuracy['sentence']:.1f}%")
    
    if val_accuracy:
        print(f"\nPRECISIÓN EN VALIDACIÓN:")
        print(f"  Por token:   {val_accuracy['token']:.1f}%")
        if 'sentence' in val_accuracy:
            print(f"  Por frase:   {val_accuracy['sentence']:.1f}%")
    
    # 4. Mostrar ejemplos
    if examples:
        print("\n" + "-" * 70)
        print("EJEMPLOS DE TRADUCCIÓN (Última época):")
        print("-" * 70)
        
        for i, example in enumerate(examples[:3], 1):  # Mostrar solo 3
            print(f"\nEjemplo {i}:")
            print(f"  Español:    {example['source']}")
            print(f"  Purepécha:  {example['target']}")
            print(f"  Predicción: {example['predicted']}")
            
            # Calcular calidad
            sim = example['similarity']
            if sim >= 90:
                calidad = "Excelente"
            elif sim >= 70:
                calidad = "Buena"
            elif sim >= 50:
                calidad = "Regular"
            else:
                calidad = "Mala"
            
            print(f"  Calidad:    {calidad} ({sim:.1f}% similitud)")
    
    print("\n" + "="*70)
    print("REPORTE COMPLETADO")
    print("="*70)