#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace {
constexpr std::uint64_t metadata_limit = 64 * 1024 * 1024;

struct File {
    explicit File(const char * path) : fd(open(path, O_RDONLY | O_CLOEXEC)) {
        if (fd < 0) {
            throw std::runtime_error("cannot open shard read-only");
        }
    }
    ~File() { close(fd); }

    int fd;
    std::uint64_t high_water = 0;
    std::uint64_t bytes_read = 0;

    static size_t read(void * opaque, void * output, std::uint64_t offset, size_t length) {
        auto & file = *static_cast<File *>(opaque);
        if (offset > metadata_limit || length > metadata_limit - offset ||
                length > metadata_limit - file.bytes_read) {
            return 0;
        }
        ssize_t count;
        do {
            count = pread(file.fd, output, length, static_cast<off_t>(offset));
        } while (count < 0 && errno == EINTR);
        if (count <= 0) {
            return 0;
        }
        file.high_water = std::max(file.high_water, offset + count);
        file.bytes_read += count;
        return static_cast<size_t>(count);
    }
};

void safe_field(std::string_view value) {
    if (value.empty() || value.find_first_of("\t\n\r") != std::string_view::npos) {
        throw std::runtime_error("invalid metadata field for inventory output");
    }
    std::cout << value;
}

void print_metadata(const gguf_context * gguf, const char * name) {
    const int64_t i = gguf_find_key(gguf, name);
    if (i < 0) {
        return;
    }
    std::cout << "kv\t" << name << '\t';
    switch (gguf_get_kv_type(gguf, i)) {
        case GGUF_TYPE_STRING: safe_field(gguf_get_val_str(gguf, i)); break;
        case GGUF_TYPE_UINT16: std::cout << gguf_get_val_u16(gguf, i); break;
        case GGUF_TYPE_UINT32: std::cout << gguf_get_val_u32(gguf, i); break;
        case GGUF_TYPE_INT32:  std::cout << gguf_get_val_i32(gguf, i); break;
        default: throw std::runtime_error(std::string("unsupported metadata type: ") + name);
    }
    std::cout << '\n';
}

void inspect(const char * path) {
    File file(path);
    struct stat status {};
    if (fstat(file.fd, &status) != 0 || !S_ISREG(status.st_mode) || status.st_size <= 0) {
        throw std::runtime_error("expected a regular shard file");
    }
    ggml_context * raw_context = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
        gguf_init_from_callback(File::read, &file, 32768, status.st_size, {true, &raw_context}),
        gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ggml(raw_context, ggml_free);
    if (!gguf || !ggml || file.high_water > gguf_get_data_offset(gguf.get())) {
        throw std::runtime_error("GGUF metadata-only parse failed or crossed the data boundary");
    }

    std::cout << "header\t" << gguf_get_version(gguf.get()) << '\t' << status.st_size << '\t'
              << gguf_get_alignment(gguf.get()) << '\t' << gguf_get_data_offset(gguf.get())
              << '\t' << file.high_water << '\t' << file.bytes_read << '\n';
    for (const char * key : {"general.architecture", "general.file_type", "split.no", "split.count",
                             "split.tensors.count", "qwen4exp.block_count", "qwen4exp.nextn_predict_layers",
                             "qwen4exp.expert_count", "qwen4exp.expert_used_count",
                             "qwen4exp.embedding_length", "qwen4exp.expert_feed_forward_length"}) {
        print_metadata(gguf.get(), key);
    }
    const int64_t n = gguf_get_n_tensors(gguf.get());
    for (int64_t i = 0; i < n; ++i) {
        const char * name = gguf_get_tensor_name(gguf.get(), i);
        const ggml_tensor * tensor = ggml_get_tensor(ggml.get(), name);
        if (!tensor || tensor->data != nullptr || tensor->buffer != nullptr) {
            throw std::runtime_error("unexpected allocated tensor");
        }
        const auto type = gguf_get_tensor_type(gguf.get(), i);
        if (tensor->type != type || !std::equal(std::begin(tensor->ne), std::end(tensor->ne),
                                               gguf_get_tensor_ne(gguf.get(), i))) {
            throw std::runtime_error("GGUF and GGML metadata differ");
        }
        std::cout << "tensor\t";
        safe_field(name);
        std::cout << '\t' << gguf_get_tensor_offset(gguf.get(), i) << '\t'
                  << gguf_get_tensor_size(gguf.get(), i) << '\t' << ggml_nbytes(tensor)
                  << '\t' << static_cast<int>(type) << '\t' << ggml_type_name(type)
                  << '\t' << ggml_blck_size(type) << '\t' << ggml_type_size(type)
                  << '\t' << int(ggml_is_contiguous(tensor));
        for (const auto dim : tensor->ne) {
            std::cout << '\t' << dim;
        }
        for (const auto stride : tensor->nb) {
            std::cout << '\t' << stride;
        }
        std::cout << '\n';
    }
}
}  // namespace

int main(int argc, char ** argv) {
    try {
        if (argc != 2) {
            throw std::runtime_error("usage: gguf-metadata-inspect SHARD");
        }
        inspect(argv[1]);
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
