import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

def causal_mask(size):
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0

def calculate_accuracy(model, dataloader, tokenizer_tgt, device, max_len=350):

    model.eval()
    correct_tokens = 0
    total_tokens = 0
    correct_sentences = 0
    total_sentences = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Calculando precisión"):
            encoder_input = batch['encoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            label = batch['label'].to(device)
            
            # Obtener predicción
            encoder_output = model.encode(encoder_input, encoder_mask)
            
            # Decodificación
            sos_idx = tokenizer_tgt.token_to_id('[SOS]')
            eos_idx = tokenizer_tgt.token_to_id('[EOS]')
            pad_idx = tokenizer_tgt.token_to_id('[PAD]')
            
            decoder_input = torch.empty(encoder_input.size(0), 1).fill_(sos_idx).type_as(encoder_input).to(device)
            
            # Generar secuencia completa
            for _ in range(max_len - 1):
                decoder_mask = torch.triu(torch.ones(1, decoder_input.size(1), decoder_input.size(1)), diagonal=1).type_as(encoder_mask) == 0
                decoder_mask = decoder_mask.to(device)
                
                out = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
                prob = model.project(out[:, -1])
                _, next_word = torch.max(prob, dim=1)
                decoder_input = torch.cat([decoder_input, next_word.unsqueeze(1)], dim=1)
                
                # Verificar si todos han generado EOS
                if (next_word == eos_idx).all():
                    break
            
            # Comparar predicciones con etiquetas verdaderas
            predictions = decoder_input[:, 1:]  # Remover SOS
            
            for pred_seq, true_seq in zip(predictions, label):
                # Remover padding y EOS para comparación
                pred_tokens = []
                for token in pred_seq:
                    if token.item() == eos_idx:
                        break
                    if token.item() != pad_idx:
                        pred_tokens.append(token.item())
                
                true_tokens = []
                for token in true_seq:
                    if token.item() == eos_idx:
                        break
                    if token.item() != pad_idx:
                        true_tokens.append(token.item())
                
                # Calcular precisión por tokens
                min_len = min(len(pred_tokens), len(true_tokens))
                if min_len > 0:
                    correct_in_seq = sum(1 for i in range(min_len) if pred_tokens[i] == true_tokens[i])
                    correct_tokens += correct_in_seq
                    total_tokens += len(true_tokens)
                    
                    # Frase correcta si todos los tokens coinciden y misma longitud
                    if correct_in_seq == len(true_tokens) and len(pred_tokens) == len(true_tokens):
                        correct_sentences += 1
                
                total_sentences += 1
    
    if total_tokens == 0:
        token_accuracy = 0
    else:
        token_accuracy = (correct_tokens / total_tokens) * 100
    
    if total_sentences == 0:
        sentence_accuracy = 0
    else:
        sentence_accuracy = (correct_sentences / total_sentences) * 100
    
    return token_accuracy, sentence_accuracy

def compare_epochs_performance(epoch_results, save_path="epoch_comparison.png"):

    epochs = [r['epoch'] for r in epoch_results]
    losses = [r['loss'] for r in epoch_results]
    accuracies = [r['accuracy'] for r in epoch_results if 'accuracy' in r]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Gráfica de pérdida
    ax1.plot(epochs, losses, 'b-o', linewidth=2, markersize=8)
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Pérdida')
    ax1.set_title('Pérdida por Época')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(epochs)
    
    # Agregar valores a la gráfica
    for i, (epoch, loss) in enumerate(zip(epochs, losses)):
        ax1.annotate(f'{loss:.3f}', 
                    xy=(epoch, loss),
                    xytext=(0, 10),
                    textcoords='offset points',
                    ha='center',
                    fontsize=9)
    
    # Gráfica de precisión (si existe)
    if accuracies and len(accuracies) == len(epochs):
        ax2.plot(epochs, accuracies, 'g-s', linewidth=2, markersize=8)
        ax2.set_xlabel('Época')
        ax2.set_ylabel('Precisión (%)')
        ax2.set_title('Precisión por Época')
        ax2.grid(True, alpha=0.3)
        ax2.set_xticks(epochs)
        
        for i, (epoch, acc) in enumerate(zip(epochs, accuracies)):
            ax2.annotate(f'{acc:.1f}%', 
                        xy=(epoch, acc),
                        xytext=(0, 10),
                        textcoords='offset points',
                        ha='center',
                        fontsize=9)
    else:
        ax2.text(0.5, 0.5, 'Datos de precisión\nno disponibles', 
                ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title('Precisión por Época')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Comparación de épocas guardada en: {save_path}")
    
    # Imprimir resumen
    print("\n" + "="*50)
    print("RESUMEN POR ÉPOCAS:")
    print("="*50)
    for result in epoch_results:
        print(f"Época {result['epoch']:2d}: Pérdida = {result['loss']:.4f}", end="")
        if 'accuracy' in result:
            print(f" | Precisión = {result['accuracy']:.1f}%")
        else:
            print()

def generate_translation_examples(model, dataloader, tokenizer_src, tokenizer_tgt, device, num_examples=5, max_len=350):

    model.eval()
    examples = []
    
    with torch.no_grad():
        count = 0
        for batch in dataloader:
            if count >= num_examples:
                break
                
            encoder_input = batch['encoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            
            source_text = batch['src_text'][0]
            target_text = batch['tgt_text'][0]
            
            # Decodificación greedy
            sos_idx = tokenizer_tgt.token_to_id('[SOS]')
            eos_idx = tokenizer_tgt.token_to_id('[EOS]')
            
            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(encoder_input).to(device)
            
            for _ in range(max_len - 1):
                decoder_mask = torch.triu(torch.ones(1, decoder_input.size(1), decoder_input.size(1)), diagonal=1).type_as(encoder_mask) == 0
                decoder_mask = decoder_mask.to(device)
                
                out = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
                prob = model.project(out[:, -1])
                _, next_word = torch.max(prob, dim=1)
                decoder_input = torch.cat([decoder_input, next_word.unsqueeze(1)], dim=1)
                
                if next_word == eos_idx:
                    break
            
            # Decodificar predicción
            predicted_ids = decoder_input.squeeze(0)[1:-1]  # Remover SOS y EOS
            predicted_text = tokenizer_tgt.decode(predicted_ids.cpu().numpy())
            
            # Calcular similitud simple (por palabras)
            pred_words = set(predicted_text.lower().split())
            target_words = set(target_text.lower().split())
            common_words = pred_words.intersection(target_words)
            
            if len(target_words) > 0:
                similarity = len(common_words) / len(target_words) * 100
            else:
                similarity = 0
            
            examples.append({
                'source': source_text,
                'target': target_text,
                'predicted': predicted_text,
                'similarity': similarity
            })
            
            count += 1
    
    return examples

def print_examples_report(examples, save_path="translation_examples.txt"):

    print("\n" + "="*60)
    print("EJEMPLOS DE TRADUCCIÓN")
    print("="*60)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("EJEMPLOS DE TRADUCCIÓN\n")
        f.write("="*60 + "\n\n")
        
        for i, example in enumerate(examples, 1):
            print(f"\nEjemplo {i}:")
            print(f"  Español:    {example['source']}")
            print(f"  Purepécha:  {example['target']}")
            print(f"  Predicción: {example['predicted']}")
            print(f"  Similitud:  {example['similarity']:.1f}%")
            
            f.write(f"Ejemplo {i}:\n")
            f.write(f"  Español:    {example['source']}\n")
            f.write(f"  Purepécha:  {example['target']}\n")
            f.write(f"  Predicción: {example['predicted']}\n")
            f.write(f"  Similitud:  {example['similarity']:.1f}%\n\n")
    
    print(f"\nEjemplos guardados en: {save_path}")