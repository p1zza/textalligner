from simalign import SentenceAligner
import matplotlib.pyplot as plt
import textwrap

myaligner = SentenceAligner(model="bert", token_type="bpe", matching_methods="mai")

def getallignment(src_sentence, trg_sentence):
    alignments = myaligner.get_word_aligns(src_sentence, trg_sentence)
    for matching_method in alignments:
        print(matching_method, ":", alignments[matching_method])
    return alignments

def save_alignment_as_image(alignments_dict, source_words, target_words, filename='alignment.png'):
    if isinstance(source_words, str):
        source_words = source_words.split()
    if isinstance(target_words, str):
        target_words = target_words.split()
    
    fig, ax = plt.subplots(figsize=(20, 8))  
    
    # ВИЗУАЛИЗАЦИЯ В ДВЕ СТРОКИ:
    # Исходный текст (русский) - наверху
    for i, word in enumerate(source_words):
        wrapped_words = textwrap.wrap(word, width=15)  # Разбиваем слово на строки
        for j, wrapped_word in enumerate(wrapped_words):
            ax.text(i * 1.5, 0.9 - j * 0.05, wrapped_word, ha='center', va='center', 
                   fontsize=10, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    # Перевод (английский) - внизу
    for i, word in enumerate(target_words):
        wrapped_words = textwrap.wrap(word, width=15)  # Разбиваем слово на строки
        for j, wrapped_word in enumerate(wrapped_words):
            ax.text(i * 1.5, 0.1 + j * 0.05, wrapped_word, ha='center', va='center', 
                   fontsize=10, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    styles = {
        'mwmf': {'color': 'red', 'linestyle': '-', 'linewidth': 2},
        'inter': {'color': 'blue', 'linestyle': '--', 'linewidth': 2},
        'itermax': {'color': 'green', 'linestyle': ':', 'linewidth': 2}
    }
    
    for method_name, alignments in alignments_dict.items():
        style = styles.get(method_name, {'color': 'black', 'linestyle': '-', 'linewidth': 1})
        
        for src_idx, tgt_idx in alignments:
            if src_idx < len(source_words) and tgt_idx < len(target_words):
                # Линии от верхней строки к нижней
                ax.plot([src_idx * 1.5, tgt_idx * 1.5], [0.85, 0.15], 
                       label=method_name if src_idx == 0 else "", 
                       **style)
    
    ax.set_xlim(-0.5, max(len(source_words), len(target_words)) * 1.5 - 0.5)
    ax.set_ylim(0, 1)
    ax.set_title('Word Alignments Comparison', fontsize=16, fontweight='bold')
    
    # Добавляем легенду только один раз для каждого метода
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))  # Убираем дубликаты
    if by_label:
        ax.legend(by_label.values(), by_label.keys(), loc='upper right')
    
    ax.axis('off')
    
    plt.tight_layout()
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Изображение сохранено как {filename}")
    plt.show()

def save_alignment_four_lines(alignments_dict, source_words, target_words, filename='alignment_four_lines.png'):
    if isinstance(source_words, str):
        source_words = source_words.split()
    if isinstance(target_words, str):
        target_words = target_words.split()
    
    fig, axes = plt.subplots(4, 1, figsize=(20, 12))  # Увеличение размера изображения
    
    # Координаты для четырех строк
    line_positions = [0.9, 0.7, 0.5, 0.3]  # позиции для каждой строки
    
    styles = {
        'mwmf': {'color': 'red', 'linestyle': '-', 'linewidth': 2},
        'inter': {'color': 'blue', 'linestyle': '--', 'linewidth': 2},
        'itermax': {'color': 'green', 'linestyle': ':', 'linewidth': 2}
    }
    
    # Список методов для отображения
    methods = list(alignments_dict.keys())
    
    for idx, method_name in enumerate(methods):
        if idx >= 4:  # Ограничиваем 4 строками
            break
            
        ax = axes[idx]
        alignments = alignments_dict[method_name]
        style = styles.get(method_name, {'color': 'black', 'linestyle': '-', 'linewidth': 1})
        
        y_position = line_positions[idx]
        
        # Исходный текст (русский) - верхняя строка для каждого метода
        for i, word in enumerate(source_words):
            wrapped_words = textwrap.wrap(word, width=15)  # Разбиваем слово на строки
            for j, wrapped_word in enumerate(wrapped_words):
                ax.text(i * 1.5, y_position + 0.08 - j * 0.05, wrapped_word, ha='center', va='center', 
                       fontsize=10, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
        
        # Перевод (английский) - нижняя строка для каждого метода
        for i, word in enumerate(target_words):
            wrapped_words = textwrap.wrap(word, width=15)  # Разбиваем слово на строки
            for j, wrapped_word in enumerate(wrapped_words):
                ax.text(i * 1.5, y_position - 0.08 + j * 0.05, wrapped_word, ha='center', va='center', 
                       fontsize=10, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
        
        # Линии выравнивания для текущего метода
        for src_idx, tgt_idx in alignments:
            if src_idx < len(source_words) and tgt_idx < len(target_words):
                ax.plot([src_idx * 1.5, tgt_idx * 1.5], [y_position + 0.05, y_position - 0.05], 
                       **style)
        
        ax.set_xlim(-0.5, max(len(source_words), len(target_words)) * 1.5 - 0.5)
        ax.set_ylim(0, 1)
        ax.set_title(f'Alignment: {method_name.upper()}', fontsize=12, fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Изображение с 4 строками сохранено как {filename}")
    plt.show()

def save_alignment_single_four_lines(alignments_dict, source_words, target_words, filename='alignment_single_four.png'):
    if isinstance(source_words, str):
        source_words = source_words.split()
    if isinstance(target_words, str):
        target_words = target_words.split()
    
    fig, ax = plt.subplots(figsize=(20, 8))  # Увеличение размера изображения
    
    # Координаты Y для каждой пары строк (исходный текст и перевод)
    # Формат: [y_исходный, y_перевод] для каждого метода
    y_positions = [
        [0.9, 0.82],   # MWMF
        [0.7, 0.62],   # INTER
        [0.5, 0.42],   # ITERMAX
        [0.3, 0.22]    # Резерв
    ]
    
    styles = {
        'mwmf': {'color': 'red', 'linestyle': '-', 'linewidth': 2},
        'inter': {'color': 'blue', 'linestyle': '--', 'linewidth': 2},
        'itermax': {'color': 'green', 'linestyle': ':', 'linewidth': 2}
    }
    
    # Список методов для отображения
    methods = list(alignments_dict.keys())
    
    for idx, method_name in enumerate(methods):
        if idx >= 4:  # Ограничиваем 4 методами
            break
            
        alignments = alignments_dict[method_name]
        style = styles.get(method_name, {'color': 'gray', 'linestyle': '-', 'linewidth': 1})
        
        y_source = y_positions[idx][0]
        y_target = y_positions[idx][1]
        
        # Метка метода
        ax.text(-1.5, y_source, f'{method_name.upper()}:', 
               ha='right', va='center', fontsize=11, fontweight='bold')
        
        # Исходный текст (русский)
        for i, word in enumerate(source_words):
            wrapped_words = textwrap.wrap(word, width=15) 
            for j, wrapped_word in enumerate(wrapped_words):
                ax.text(i * 1.5, y_source - j * 0.05, wrapped_word, ha='center', va='center', 
                       fontsize=9, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
        
        # Перевод (английский)
        for i, word in enumerate(target_words):
            wrapped_words = textwrap.wrap(word, width=15) 
            for j, wrapped_word in enumerate(wrapped_words):
                ax.text(i * 1.5, y_target + j * 0.05, wrapped_word, ha='center', va='center', 
                       fontsize=9, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
        
        # Линии выравнивания для текущего метода
        for src_idx, tgt_idx in alignments:
            if src_idx < len(source_words) and tgt_idx < len(target_words):
                ax.plot([src_idx * 1.5, tgt_idx * 1.5], [y_source - 0.02, y_target + 0.02], 
                       **style)
    
    ax.set_xlim(-2, max(len(source_words), len(target_words)) * 1.5 + 0.5)
    ax.set_ylim(0.1, 1)
    ax.set_title('Word Alignments - Four Methods Comparison', fontsize=12, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Изображение (4 метода в одном графике) сохранено как {filename}")
    plt.show()

# Ваши данные (списки слов)
src_sentence = "He wished, feebly, that the weight could be just enough to drag him gently down to the bottom, and end it all."
trg_sentence = "У него появилось смутное желание, чтобы этот груз незаметно увлек его на дно, и тогда наконец все будет кончено."

# Получаем выравнивания
alignments_dict = getallignment(src_sentence.split(), trg_sentence.split())

# Визуализация в четыре строки в одном графике
save_alignment_single_four_lines(alignments_dict, src_sentence, trg_sentence, 'word_alignments_single_four.png')