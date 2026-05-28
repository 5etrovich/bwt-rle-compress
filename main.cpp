#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

/*
 * Утилита сжатия данных на основе BWT + RLE.
 *
 * Алгоритм работы:
 * 1. Исходный файл разбивается на блоки фиксированного размера (BLOCK_SIZE = 100 000 байт).
 *    Каждый блок обрабатывается независимо.
 * 2. Над блоком выполняется преобразование Барроуза-Уилера (BWT).
 *    Оно переставляет байты таким образом, что одинаковые символы группируются вместе,
 *    но само по себе не уменьшает размер.
 * 3. Результат BWT (последний столбец матрицы циклических сдвигов) сжимается
 *    при помощи RLE (Run-Length Encoding) — последовательности повторяющихся байт
 *    заменяются парами (счётчик, байт). Счётчик от 1 до 255.
 * 4. Сжатый блок записывается в выходной файл в виде:
 *    [orig_size : uint32_t big-endian]  // размер исходного блока (0 = конец файла)
 *    [bwt_idx  : uint32_t big-endian]   // номер строки в отсортированной матрице,
 *                                       // соответствующий исходной последовательности
 *    [rle_size : uint32_t big-endian]   // размер RLE-данных в байтах
 *    [rle_data : rle_size байт]        // последовательность пар (счётчик, байт)
 *
 *    После последнего блока записывается orig_size = 0 как маркер конца.
 *
 * Обратное преобразование (распаковка):
 * - Считываются блоки до маркера конца.
 * - RLE-данные распаковываются в исходный BWT-столбец.
 * - По BWT-столбцу и сохранённому индексу восстанавливается оригинальный блок
 *   (алгоритм обратного BWT через LF-mapping).
 * - Восстановленные блоки конкатенируются в выходной файл.
 *
 * Обоснование выбора формата и параметров:
 * 1. BWT + RLE – классическая комбинация, эффективная для текстов и многих бинарных данных.
 *    BWT группирует повторяющиеся байты, после чего RLE даёт значительное сжатие.
 * 2. Блочная обработка (100 000 байт) не требует загрузки всего файла в память и позволяет
 *    распараллеливать сжатие (потенциально). Размер блока выбран как компромисс между
 *    эффективностью сжатия (чем больше блок, тем лучше группировка) и использованием памяти.
 * 3. Порядок байт в заголовках – big-endian (сетевой порядок). Это гарантирует однозначное
 *    представление чисел на всех платформах без дополнительных преобразований.
 * 4. Счётчик RLE занимает 1 байт (1–255). Этого достаточно, так как после BWT длины серий
 *    обычно не превышают нескольких десятков, а редкие длинные цепочки эффективно разбиваются.
 * 5. Прямая работа с беззнаковыми байтами (uint8_t) исключает проблемы знаковости char
 *    и гарантирует корректную обработку любых бинарных данных (0x00 – 0xFF).
 * 6. Проверки целостности при декомпрессии (размеры, индекс BWT) предотвращают краши
 *    на повреждённых файлах.
 *
 * Примечания:
 * - Пустой входной файл: compress сразу записывает orig_size = 0, выходной файл состоит
 *   из 4 байт (0x00 00 00 00). Decompress корректно обрабатывает такой файл, ничего не выводя.
 * - Расширение выходного файла при сжатии – .bwtrle, при распаковке ожидается .bwtrle.
 */

// Записывает uint32_t как 4 байта (big-endian) — порядок не зависит от архитектуры.
void write_u32(std::ostream& out, uint32_t v) {
    uint8_t buf[4] = {
        static_cast<uint8_t>(v >> 24),
        static_cast<uint8_t>(v >> 16),
        static_cast<uint8_t>(v >>  8),
        static_cast<uint8_t>(v)
    };
    out.write(reinterpret_cast<char*>(buf), 4);
}

bool read_u32(std::istream& in, uint32_t& v) {
    uint8_t buf[4];
    if (!in.read(reinterpret_cast<char*>(buf), 4)) return false;
    v = (static_cast<uint32_t>(buf[0]) << 24) |
        (static_cast<uint32_t>(buf[1]) << 16) |
        (static_cast<uint32_t>(buf[2]) <<  8) |
         static_cast<uint32_t>(buf[3]);
    return true;
}

// Прямое BWT-преобразование блока.
// Строим все циклические сдвиги, сортируем, берём последний столбец.
// Возвращает {преобразованный блок, индекс оригинала в отсортированном списке}.
// Индекс нужен при обратном преобразовании.
std::pair<std::vector<uint8_t>, uint32_t> bwt_encode(const std::vector<uint8_t>& data) {
    const size_t n = data.size();

    // Удваиваем данные, чтобы сравнивать циклические сдвиги без взятия остатка от деления.
    // Сдвиг i — это data[i..i+n-1] в удвоенном массиве.
    std::vector<uint8_t> doubled(data.begin(), data.end());
    doubled.insert(doubled.end(), data.begin(), data.end());

    std::vector<uint32_t> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](uint32_t a, uint32_t b) {
        return std::lexicographical_compare(
            doubled.begin() + a, doubled.begin() + a + n,
            doubled.begin() + b, doubled.begin() + b + n
        );
    });

    std::vector<uint8_t> last(n);
    uint32_t orig_idx = 0;
    for (size_t i = 0; i < n; ++i) {
        last[i] = data[(indices[i] + n - 1) % n];
        if (indices[i] == 0) orig_idx = static_cast<uint32_t>(i);
    }

    return {last, orig_idx};
}

// Обратное BWT через LF-mapping.
// Last — последний столбец (выход bwt_encode), orig_idx — сохранённый индекс.
// Алгоритм: из last восстанавливаем первый столбец (сортировка),
// считаем rank каждого байта, и идём по LF-ссылкам справа налево.
std::vector<uint8_t> bwt_decode(const std::vector<uint8_t>& last, uint32_t orig_idx) {
    const size_t n = last.size();

    std::vector<uint32_t> count(256, 0);
    for (uint8_t b : last) ++count[b];

    // first[b] — с какой позиции байт b начинается в первом (отсортированном) столбце
    std::vector<uint32_t> first(256, 0);
    uint32_t total = 0;
    for (int i = 0; i < 256; ++i) {
        first[i] = total;
        total += count[i];
    }

    // rank[i] — сколько раз last[i] встречался левее позиции i
    std::fill(count.begin(), count.end(), 0);
    std::vector<uint32_t> rank_arr(n);
    for (size_t i = 0; i < n; ++i) {
        rank_arr[i] = count[last[i]]++;
    }

    std::vector<uint8_t> result(n);
    uint32_t row = orig_idx;
    for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
        result[i] = last[row];
        row = first[last[row]] + rank_arr[row];
    }

    return result;
}

std::vector<uint8_t> rle(const std::vector<uint8_t>& data) {
    std::vector<uint8_t> out;
    if (data.empty()) return out;
    out.reserve(data.size());

    uint8_t prev = data[0];
    uint8_t counter = 1;
    for (size_t i = 1; i < data.size(); ++i) {
        if (data[i] == prev && counter < 255) {
            ++counter;
        } else {
            out.push_back(counter);
            out.push_back(prev);
            prev = data[i];
            counter = 1;
        }
    }
    out.push_back(counter);
    out.push_back(prev);
    return out;
}

std::vector<uint8_t> rld(const std::vector<uint8_t>& data) {
    std::vector<uint8_t> out;
    for (size_t i = 0; i + 1 < data.size(); i += 2) {
        out.insert(out.end(), data[i], data[i + 1]);
    }
    return out;
}

constexpr uint32_t BLOCK_SIZE = 100'000;

// Pipeline сжатия: читаем блоками, каждый блок → bwt_encode → rle() → пишем в файл.
// Формат каждого блока: [orig_size 4б][bwt_idx 4б][rle_size 4б][rle-данные].
// В конце записывается orig_size=0 как маркер конца файла.
void compress(std::istream& input, std::ostream& output) {
    std::vector<uint8_t> block(BLOCK_SIZE);

    while (true) {
        input.read(reinterpret_cast<char*>(block.data()), BLOCK_SIZE);
        auto n = static_cast<uint32_t>(input.gcount());
        if (n == 0) break;
        block.resize(n);

        auto [bwt_data, orig_idx] = bwt_encode(block);
        auto rle_data = rle(bwt_data);

        write_u32(output, n);
        write_u32(output, orig_idx);
        write_u32(output, static_cast<uint32_t>(rle_data.size()));
        output.write(reinterpret_cast<const char*>(rle_data.data()),
                     static_cast<std::streamsize>(rle_data.size()));

        block.resize(BLOCK_SIZE);
    }

    write_u32(output, 0);
}

// Pipeline декомпрессии: читаем заголовок блока → rld() → bwt_decode → пишем оригинал.
void decompress(std::istream& input, std::ostream& output) {
    while (true) {
        uint32_t orig_size;
        if (!read_u32(input, orig_size)) {
            std::cerr << "Error: неожиданный конец файла\n";
            return;
        }
        if (orig_size == 0) break;
        if (orig_size > BLOCK_SIZE) {
            std::cerr << "Error: повреждённый файл (orig_size слишком большой)\n";
            return;
        }

        uint32_t orig_idx, rle_size;
        if (!read_u32(input, orig_idx) || !read_u32(input, rle_size)) {
            std::cerr << "Error: неожиданный конец файла\n";
            return;
        }
        if (rle_size > 2 * BLOCK_SIZE) {
            std::cerr << "Error: повреждённый файл (rle_size слишком большой)\n";
            return;
        }

        std::vector<uint8_t> rle_data(rle_size);
        if (!input.read(reinterpret_cast<char*>(rle_data.data()),
                        static_cast<std::streamsize>(rle_size))) {
            std::cerr << "Error: неожиданный конец файла\n";
            return;
        }

        auto bwt_data = rld(rle_data);
        if (bwt_data.size() != orig_size) {
            std::cerr << "Error: повреждённый файл (размер BWT-данных не совпадает с ожидаемым)\n";
            return;
        }
        if (orig_idx >= orig_size) {
            std::cerr << "Error: повреждённый файл (некорректный bwt_idx)\n";
            return;
        }
        auto block = bwt_decode(bwt_data, orig_idx);

        output.write(reinterpret_cast<char*>(block.data()),
                     static_cast<std::streamsize>(block.size()));
    }
}

int main() {
    std::cout << "Выберете что сделать с файлом" << std::endl << "Сжать - 1" << std::endl << "Разжать - 2" << std::endl;
    int choice;
    std::string input, output;
    if (!(std::cin >> choice) || (choice != 1 && choice != 2)) {
        std::cerr << "1 или 2\n";
        return 1;
    }
    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');

    if (choice == 1) {
        std::cout << "Укажите имя сжимаемого файла:" << std::endl;
        std::getline(std::cin, input);
        output = input + ".bwtrle";
    } else if (choice == 2) {
        std::cout << "Укажите имя разжимаемого файла:" << std::endl;
        std::getline(std::cin, input);
        const std::string ext = ".bwtrle";
        if (input.size() < ext.size() || input.substr(input.size() - ext.size()) != ext) {
            std::cerr << "Error: файл должен иметь расширение .bwtrle\n";
            return 1;
        }
        output = input.substr(0, input.size() - ext.size());
    }

    std::ifstream file(input, std::ios::binary);
    if (!file) {
        std::cerr << "Error: Cannot open input file " << input << '\n';
        return 1;
    }

    std::ofstream out_file(output, std::ios::binary);
    if (!out_file) {
        std::cerr << "Error: Cannot open output file " << output << '\n';
        return 1;
    }
    if (choice == 1) {
        compress(file, out_file);
    }
    else if (choice == 2) {
        decompress(file, out_file);
    }
    return 0;
}
