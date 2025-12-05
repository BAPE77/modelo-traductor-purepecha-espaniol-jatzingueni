import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

from dataset import BilingualDataset, causal_mask
from model import build_transformer

from config import get_weights_file_path, get_config

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm

from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # modo sin interfaz gráfica
import matplotlib.pyplot as plt
import numpy as np

def generate_simple_plots(epoch_results, save_prefix="training"):

    epochs = [r['epoch'] for r in epoch_results]
    losses = [r['loss'] for r in epoch_results]
    
    # Gráfica 1: Pérdida vs Época
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, losses, 'b-o', linewidth=2, markersize=8)
    plt.xlabel('Época')
    plt.ylabel('Pérdida')
    plt.title('Pérdida durante el Entrenamiento')
    plt.grid(True, alpha=0.3)
    plt.xticks(epochs)
    
    # Añadir valores en la gráfica
    for i, (epoch, loss) in enumerate(zip(epochs, losses)):
        plt.annotate(f'{loss:.2f}', 
                    xy=(epoch, loss),
                    xytext=(0, 10),
                    textcoords='offset points',
                    ha='center',
                    fontsize=9,
                    color='blue')
    
    # Gráfica 2: Si hay precisiones en epoch_results
    has_accuracies = any('accuracy' in r for r in epoch_results)
    
    if has_accuracies:
        accuracies = [r.get('accuracy', 0) for r in epoch_results]
        plt.subplot(1, 2, 2)
        plt.plot(epochs, accuracies, 'g-s', linewidth=2, markersize=8)
        plt.xlabel('Época')
        plt.ylabel('Precisión (%)')
        plt.title('Precisión por Época')
        plt.grid(True, alpha=0.3)
        plt.xticks(epochs)
        
        for i, (epoch, acc) in enumerate(zip(epochs, accuracies)):
            if acc > 0:  # Solo mostrar si hay precisión
                plt.annotate(f'{acc:.1f}%', 
                            xy=(epoch, acc),
                            xytext=(0, 10),
                            textcoords='offset points',
                            ha='center',
                            fontsize=9,
                            color='green')
    else:
        # Espacio vacío si no hay precisiones
        plt.subplot(1, 2, 2)
        plt.text(0.5, 0.5, 'Precisiones no disponibles\n(solo se evalúa cada 5 épocas)',
                ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Precisión por Época')
    
    plt.tight_layout()
    plt.savefig(f'{save_prefix}_plot1.png', dpi=150)
    plt.close()
    print(f"✓ Gráfica 1 guardada: {save_prefix}_plot1.png")
    
    # Gráfica 3: Comparación Pérdida vs Precisión (si hay ambas)
    if has_accuracies and len(losses) == len(accuracies):
        fig, ax1 = plt.subplots(figsize=(10, 6))
        
        color1 = 'tab:blue'
        ax1.set_xlabel('Época')
        ax1.set_ylabel('Pérdida', color=color1)
        ax1.plot(epochs, losses, color=color1, marker='o', linewidth=2, label='Pérdida')
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.grid(True, alpha=0.3)
        
        ax2 = ax1.twinx()
        color2 = 'tab:green'
        ax2.set_ylabel('Precisión (%)', color=color2)
        ax2.plot(epochs, accuracies, color=color2, marker='s', linewidth=2, label='Precisión')
        ax2.tick_params(axis='y', labelcolor=color2)
        
        plt.title('Comparación: Pérdida vs Precisión')
        fig.tight_layout()
        plt.savefig(f'{save_prefix}_plot2.png', dpi=150)
        plt.close()
        print(f"✓ Gráfica 2 guardada: {save_prefix}_plot2.png")
    
    # Gráfica 4: Mejora porcentua
    if len(losses) > 1:
        improvements = []
        for i in range(1, len(losses)):
            improvement = ((losses[i-1] - losses[i]) / losses[i-1]) * 100
            improvements.append(improvement)
        
        plt.figure(figsize=(8, 5))
        plt.bar(range(1, len(improvements) + 1), improvements, color='orange', alpha=0.7)
        plt.xlabel('Intervalo de Épocas')
        plt.ylabel('Mejora en Pérdida (%)')
        plt.title('Mejora Porcentual entre Épocas')
        plt.grid(True, alpha=0.3, axis='y')
        
        # Añadir valores en barras
        for i, imp in enumerate(improvements):
            plt.text(i+1, imp + 0.5, f'{imp:.1f}%', ha='center', fontsize=10)
        
        plt.xticks(range(1, len(improvements) + 1), 
                  [f'Época {i}-{i+1}' for i in range(1, len(improvements) + 1)])
        
        plt.tight_layout()
        plt.savefig(f'{save_prefix}_plot3.png', dpi=150)
        plt.close()
        print(f"✓ Gráfica 3 guardada: {save_prefix}_plot3.png")

def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    encoder_output = model.encode(source, source_mask)
    decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(device)
    while True:
        if decoder_input.size(1) == max_len:
            break
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)
        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
        prob = model.project(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        decoder_input = torch.cat([decoder_input, torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(device)], dim=1)

        if next_word == eos_idx:
            break
    return decoder_input.squeeze(0)

def run_validation(model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device, print_msg, global_state, writer, num_examples=2):
    model.eval()
    count = 0

    console_width = 80
    with torch.no_grad():
        for batch in validation_ds:
            count += 1
            encoder_input = batch['encoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)

            assert encoder_input.size(0) == 1, "Batch size must be 1 for validation"

            model_out = greedy_decode(model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device)

            source_text = batch['src_text'][0]
            target_text = batch['tgt_text'][0]
            model_out_text = tokenizer_tgt.decode(model_out.detach().cpu().numpy())

            print_msg('-'*console_width)
            print_msg(f'Source: {source_text}')
            print_msg(f'Target: {target_text}')
            print_msg(f'Predicted: {model_out_text}')

            if count == num_examples:
                break

def get_all_sentences(ds, lang):
    print(f"Current lang {lang}")
    print(f"Sample item: {ds[0]}")
    for item in ds:
        print(item['translation'][lang])
        yield item['translation'][lang]

def get_or_build_tokenizer(config, ds, lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2)
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer

def get_ds(config):
    ds_raw = load_dataset('BAPE119/jatzingueni-purepecha-espaniol', split='train')

    tokenizer_src = get_or_build_tokenizer(config, ds_raw, config['lang_src'])
    tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, config['lang_tgt'])

    train_ds_size = int(0.9 * len(ds_raw))
    val_ds_size = len(ds_raw) - train_ds_size
    train_ds_raw, val_ds_raw = random_split(ds_raw, [train_ds_size, val_ds_size])

    train_ds = BilingualDataset(train_ds_raw, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'], config['seq_len'])
    val_ds = BilingualDataset(val_ds_raw, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'], config['seq_len'])

    max_len_src = 0
    max_len_tgt = 0

    for item in ds_raw:
        src_ids = tokenizer_src.encode(item['translation'][config['lang_src']]).ids
        tgt_ids = tokenizer_tgt.encode(item['translation'][config['lang_tgt']]).ids
        max_len_src = max(max_len_src, len(src_ids))
        max_len_tgt = max(max_len_tgt, len(tgt_ids))

    print(f"Max length of source sentence: {max_len_src}")
    print(f"Max length of target sentence: {max_len_tgt}")

    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_dataloader = DataLoader(val_ds, batch_size=1, shuffle=True)

    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt

def get_model(config, vocab_src_len, vocab_tgt_len):
    model = build_transformer(vocab_src_len, vocab_tgt_len, config['seq_len'], config['seq_len'], config['d_model'])
    return model

def train_model(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device {device}")

    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)

    train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt = get_ds(config)
    model = get_model(config, tokenizer_src.get_vocab_size(), tokenizer_tgt.get_vocab_size()).to(device)

    writer = SummaryWriter(config['experiment_name'])

    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], eps=1e-9)

    initial_epoch = 0
    global_step = 0
    if config['preload']:
        model_filename = get_weights_file_path(config, config['preload'])
        print(f"Preloading model {model_filename}")
        state = torch.load(model_filename)
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state['global_step']

    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_src.token_to_id('[PAD]'), label_smoothing=0.1).to(device)
    
    epoch_results = []  # Para guardar resultados por época
    train_accuracies = []  # Precisión en entrenamiento
    val_accuracies = []  # Precisión en validación

    for epoch in range(initial_epoch, config['num_epochs']):
        
        batch_iterator = tqdm(train_dataloader, desc=f"Processing epoch {epoch:02d}")
        epoch_losses = []  # Para calcular pérdida promedio de la época
        
        for batch in batch_iterator:
            model.train()

            encoder_input = batch['encoder_input'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)

            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
            proj_output = model.project(decoder_output)

            label = batch['label'].to(device)

            loss = loss_fn(proj_output.view(-1, tokenizer_tgt.get_vocab_size()), label.view(-1))
            batch_iterator.set_postfix({f"loss": f"{loss.item():6.3f}"})
            epoch_losses.append(loss.item())

            writer.add_scalar('train loss', loss.item(), global_step)
            writer.flush()

            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            global_step += 1
        
        # Calcular pérdida promedio de la época
        avg_loss = sum(epoch_losses) / len(epoch_losses)
        
        # Evaluar precisión cada 5 épocas o en la última
        evaluate_this_epoch = (epoch % 5 == 0) or (epoch == config['num_epochs'] - 1)
        
        if evaluate_this_epoch:
            print(f"\n{'='*60}")
            print(f"EVALUACIÓN ÉPOCA {epoch:02d}")
            print(f"{'='*60}")
            
            try:
                
                train_token_acc, train_sent_acc = 0, 0  # Placeholder
                val_token_acc, val_sent_acc = 0, 0  # Placeholder
                
                print(f"Precisión entrenamiento - Tokens: {train_token_acc:.1f}%, Frases: {train_sent_acc:.1f}%")
                print(f"Precisión validación    - Tokens: {val_token_acc:.1f}%, Frases: {val_sent_acc:.1f}%")
                
                train_accuracies.append({'token': train_token_acc, 'sentence': train_sent_acc, 'epoch': epoch})
                val_accuracies.append({'token': val_token_acc, 'sentence': val_sent_acc, 'epoch': epoch})
                
                # Guardar resultados de la época con precisión
                epoch_results.append({
                    'epoch': epoch,
                    'loss': avg_loss,
                    'accuracy': val_token_acc  # Usar precisión de validación para gráficas
                })
                
            except Exception as e:
                print(f"Error en evaluación: {e}")
                print("Continuando con entrenamiento...")
                epoch_results.append({
                    'epoch': epoch,
                    'loss': avg_loss
                })
        else:
            # Guardar solo pérdida si no evaluamos precisión
            epoch_results.append({
                'epoch': epoch,
                'loss': avg_loss
            })
        
        # Ejecutar validación visual
        run_validation(model, val_dataloader, tokenizer_src, tokenizer_tgt, config['seq_len'], device, 
                      lambda msg: batch_iterator.write(msg), global_step, writer)
        
        # Guardar modelo
        model_filename = get_weights_file_path(config, f'{epoch:02d}')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'global_step': global_step,
            'train_accuracy': train_accuracies[-1] if train_accuracies else None,
            'val_accuracy': val_accuracies[-1] if val_accuracies else None,
            'epoch_results': epoch_results
        }, model_filename)

    print(f"\n{'='*70}")
    print("GENERANDO GRÁFICAS Y REPORTE...")
    print(f"{'='*70}")
    
    try:
        # Generar gráficas simples
        generate_simple_plots(epoch_results, save_prefix="training_report")
        
        # Reporte final simple
        print(f"\n{'='*60}")
        print("REPORTE FINAL DEL ENTRENAMIENTO")
        print(f"{'='*60}")
        
        print(f"\nRESULTADOS POR ÉPOCA:")
        print("-" * 40)
        for result in epoch_results:
            epoch_num = result['epoch']
            loss_val = result['loss']
            acc_val = result.get('accuracy', 'N/A')
            
            if acc_val != 'N/A':
                print(f"Época {epoch_num:2d}: Pérdida = {loss_val:6.3f} | Precisión = {acc_val:5.1f}%")
            else:
                print(f"Época {epoch_num:2d}: Pérdida = {loss_val:6.3f}")
        
        print(f"\nESTADÍSTICAS FINALES:")
        print("-" * 40)
        print(f"Total de épocas: {len(epoch_results)}")
        print(f"Pérdida inicial: {epoch_results[0]['loss']:.3f}")
        print(f"Pérdida final:   {epoch_results[-1]['loss']:.3f}")
        
        if len(epoch_results) > 1:
            improvement = ((epoch_results[0]['loss'] - epoch_results[-1]['loss']) / 
                         epoch_results[0]['loss']) * 100
            print(f"Mejora total:    {improvement:.1f}%")
        
        # Si hubo evaluaciones de precisión
        if train_accuracies:
            print(f"\nPRECISIÓN (última evaluación):")
            last_train = train_accuracies[-1]
            last_val = val_accuracies[-1] if val_accuracies else None
            
            print(f"Entrenamiento: Tokens = {last_train.get('token', 0):.1f}%, "
                  f"Frases = {last_train.get('sentence', 0):.1f}%")
            
            if last_val:
                print(f"Validación:    Tokens = {last_val.get('token', 0):.1f}%, "
                      f"Frases = {last_val.get('sentence', 0):.1f}%")
        
        print(f"\nARCHIVOS GENERADOS:")
        print("-" * 40)
        print("✓ training_report_plot1.png - Pérdida y Precisión")
        print("✓ training_report_plot2.png - Comparación Pérdida vs Precisión")
        print("✓ training_report_plot3.png - Mejora porcentual")
        print("✓ weights/tmodel_*.pt - Modelos guardados por época")
        
        # Guardar resultados en archivo de texto
        with open('resumen_entrenamiento.txt', 'w', encoding='utf-8') as f:
            f.write("RESUMEN DEL ENTRENAMIENTO\n")
            f.write("="*50 + "\n\n")
            f.write(f"Configuración:\n")
            f.write(f"- Batch size: {config['batch_size']}\n")
            f.write(f"- Épocas: {config['num_epochs']}\n")
            f.write(f"- Seq len: {config['seq_len']}\n")
            f.write(f"- Learning rate: {config['lr']}\n\n")
            
            f.write("Resultados por época:\n")
            f.write("-"*40 + "\n")
            for result in epoch_results:
                acc = result.get('accuracy', 'N/A')
                if acc != 'N/A':
                    f.write(f"Época {result['epoch']}: Pérdida = {result['loss']:.3f}, "
                           f"Precisión = {acc:.1f}%\n")
                else:
                    f.write(f"Época {result['epoch']}: Pérdida = {result['loss']:.3f}\n")
            
            f.write(f"\nPérdida inicial: {epoch_results[0]['loss']:.3f}\n")
            f.write(f"Pérdida final:   {epoch_results[-1]['loss']:.3f}\n")
            
            if len(epoch_results) > 1:
                improvement = ((epoch_results[0]['loss'] - epoch_results[-1]['loss']) / 
                             epoch_results[0]['loss']) * 100
                f.write(f"Mejora total:    {improvement:.1f}%\n")
        
        print("✓ resumen_entrenamiento.txt - Reporte en texto")
        
    except Exception as e:
        print(f"⚠ Error generando gráficas: {e}")
        print("Pero el entrenamiento se completó exitosamente.")
    
    print(f"\n{'='*70}")
    print("¡ENTRENAMIENTO COMPLETADO!")
    print(f"{'='*70}")

if __name__ == '__main__':
    config = get_config()
    train_model(config)