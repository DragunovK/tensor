#pragma once

#include <vector>
#include <memory>
#include <stdexcept>
#include <format>
#include <ranges>
#include <cmath>
#include <sstream>
#include <string>
#include <numeric>
#include <algorithm>
#include <ostream>
#include <iomanip>
#include <random>
#include <chrono>

namespace tensor {

auto print_ndarray(std::ostream& os,
                   std::vector<double> const& data,
                   std::vector<size_t> const& shape,
                   size_t max_line = 75,
                   size_t edge_items = 3,
                   size_t threshold = 1000) -> void;

static auto product(const std::vector<size_t>& v, size_t start_idx = 0) -> size_t {
    auto p = size_t{1};
    for (auto i = start_idx; i < v.size(); ++i)
        p *= v[i];
    return p;
}

static auto make_strides(std::vector<size_t> const& shape) -> std::vector<size_t> {
    std::vector<size_t> s(shape.size(), 1);
    for (int d = static_cast<int>(shape.size()) - 2; d >= 0; --d) {
        s[d] = s[d + 1] * shape[d + 1];
    }
    return s;
}

static auto max_width(std::vector<double> const& data) -> size_t {
    size_t w = 0;
    for (double v : data) {
        std::ostringstream os;
        os << v;
        w = std::max(w, os.str().size());
    }
    return w;
}

static void print_recursive(std::ostream& os,
                            const std::vector<double>& data,
                            const std::vector<size_t>& shape,
                            const std::vector<size_t>& stride,
                            size_t dim,
                            size_t& offset,
                            size_t indent,
                            size_t width,
                            size_t max_line,
                            size_t edge_items,
                            size_t threshold,
                            size_t total_elems) {
    const bool is_leaf = (dim + 1 == shape.size());
    const size_t len = shape[dim];
    const bool do_ellipsis = (total_elems > threshold) && (len > 2 * edge_items);

    if (is_leaf) {
        os << "[";
        size_t line_len = 1 + indent; // rough tracker

        auto emit_token = [&](const std::string& tok, bool first) {
            if (!first) {
                if (line_len + 1 + tok.size() > max_line) {
                    os << "\n" << std::string(indent + 1, ' ');
                    line_len = indent + 1;
                } else {
                    os << " ";
                    line_len += 1;
                }
            }
            os << tok;
            line_len += tok.size();
            };

        auto emit_value = [&](double v, bool first) {
            std::ostringstream tmp;
            tmp << std::setw(width) << v;
            emit_token(tmp.str(), first);
            };

        if (!do_ellipsis) {
            for (size_t i = 0; i < len; ++i) {
                emit_value(data[offset + i], i == 0);
            }
            offset += len;
        } else {
            for (size_t i = 0; i < edge_items; ++i) {
                emit_value(data[offset + i], i == 0);
            }
            emit_token("...", (edge_items == 0));
            const size_t mid = len - 2 * edge_items;
            offset += edge_items + mid;
            for (size_t i = len - edge_items; i < len; ++i) {
                emit_value(data[offset + (i - (len - edge_items))], false);
            }
            offset += edge_items;
        }

        os << "]";
        return;
    }

    os << "[";
    const size_t block = stride[dim];

    auto print_slice = [&](size_t i, bool first) {
        if (!first) {
            os << "\n" << std::string(indent + 1, ' ');
        }
        size_t inner_off = offset + i * block;
        print_recursive(os, data, shape, stride, dim + 1,
                        inner_off, indent + 1, width, max_line,
                        edge_items, threshold, total_elems);
        };

    if (!do_ellipsis) {
        for (size_t i = 0; i < len; ++i) {
            print_slice(i, i == 0);
        }
        offset += len * block;
    } else {
        for (size_t i = 0; i < edge_items; ++i) {
            print_slice(i, i == 0);
        }
        os << "\n" << std::string(indent + 1, ' ') << "...";
        for (size_t i = len - edge_items; i < len; ++i) {
            os << "\n" << std::string(indent + 1, ' ');
            print_slice(i, true);
        }
        offset += len * block;
    }

    os << "]";
}

auto print_ndarray(std::ostream& os,
                   std::vector<double> const& data,
                   std::vector<size_t> const& shape,
                   size_t max_line,
                   size_t edge_items,
                   size_t threshold) -> void {
    const size_t total = product(shape);
    const size_t width = max_width(data);
    const auto stride = make_strides(shape);

    size_t offset = 0;
    print_recursive(os, data, shape, stride, 0, offset, 0, width, max_line, edge_items, threshold, total);

    os << " (";
    for (size_t i = 0; i < shape.size() - 1; i++) {
        os << shape[i] << ", ";
    }
    os << shape[shape.size() - 1] << ")";
}


// Binary operators
namespace ops::bin {
struct plus {
    auto operator()(double x, double y) -> double {
        return x + y;
    }
};

struct minus {
    auto operator()(double x, double y) -> double {
        return x - y;
    }
};

struct mult {
    auto operator()(double x, double y) -> double {
        return x * y;
    }
};

struct div {
    auto operator()(double x, double y) -> double {
        return x / y;
    }
};

struct pow {
    auto operator()(double x, double y) -> double {
        return std::pow(x, y);
    }
};
}

// Unary operators
namespace ops::un {
struct minus {
    auto operator()(double x) -> double {
        return -x;
    }
};

struct exp {
    auto operator()(double x) -> double {
        return std::exp(x);
    }
};

template<double base>
struct log_base {
    static_assert(base > 0 && base != 1, "log base must be > 0 and != 1");
    static constexpr double one_over_log_base = 1.0 / std::log(base);

    auto operator()(double x) -> double {
        return std::log(x) * one_over_log_base;
    }
};

struct log {
    auto operator()(double x) -> double {
        return std::log(x);
    }
};
}

namespace gens {
struct sequence {
    double current;
    double step;

    sequence(const double start, const double step) : current(start - step), step(step) {}

    auto operator()() -> double {
        this->current += this->step;
        return this->current;
    }
};

struct random {
    std::random_device rd;
    std::mt19937 gen;
    std::uniform_real_distribution<double> dist;

    random(const double lower, const double upper) {
        gen = std::mt19937(rd());
        dist = std::uniform_real_distribution<double>(lower, upper);
    }

    double operator()() {
        return dist(gen);
    }
};
}


using shape_t = std::vector<size_t>;

inline auto assert_matmul_shape_match(shape_t const& l, shape_t const& r) -> void {
    if (l.size() < 2) {
        throw std::runtime_error(std::format("Shape {} is invalid for matmul (should be at least 2 dims).",
                                             l));
    }

    if (r.size() < 2) {
        throw std::runtime_error(std::format("Shape {} is invalid for matmul (should be at least 2 dims).",
                                             r));
    }

    if (l.size() != r.size() || l[l.size() - 1] != r[r.size() - 2]) {
        throw std::runtime_error(std::format("Incompatible shapes for matmul. {} and {} do not match.",
                                             l, r));
    }

    for (auto i = size_t{0}; i < l.size() - 2; i++) {
        if (l[i] != r[i]) {
            throw std::runtime_error(std::format("Matmul higher dimensions mismatch. {} in {} and {} in {} do not match.",
                                                 l[i], l, r[i], r));
        }
    }
}

static auto __matmul_2d(std::vector<double>::const_iterator const& l_begin,
                        std::vector<double>::const_iterator const& r_begin,
                        std::vector<double>::iterator const& res_begin,
                        const size_t l_n, const size_t l_m, const size_t r_m) -> void {
    for (auto i = size_t{0}; i < l_n; i++) {
        for (auto j = size_t{0}; j < r_m; j++) {
            for (auto k = size_t{0}; k < l_m; k++) {
                *(res_begin + i * r_m + j) += *(l_begin + i * l_m + k) * *(r_begin + k * r_m + j);
            }
        }
    }
}

static inline auto __idx_nd_to_1d(shape_t const& shape, shape_t const& idxs) -> size_t {
    auto prod = size_t{0};
    auto sum = idxs[0];
    for (auto idx_i = size_t{1}; idx_i < idxs.size(); idx_i++) {
        prod = sum * shape[idx_i];
        sum = prod + idxs[idx_i];
    }
    return sum;
}

inline auto assert_ew_shape_match(shape_t const& l, shape_t const& r) -> void {
    if (l.size() != r.size()) {
        throw std::runtime_error(std::format("Shape mismatch for ew op. {} and {} do not match.", l,
                                             r));
    }

    for (auto [l_i, r_i] : std::views::zip(l, r)) {
        if (l_i != r_i) {
            throw std::runtime_error(std::format("Shape mismatch for ew op. {} in {} and {} in {} do not match.", l_i,
                                                 l, r_i, r));
        }
    }
}

class Tensor {
private:
    std::vector<double> _data;
    shape_t _shape = {1};
    size_t _len = 0;

public:
    Tensor() = default;

    Tensor(Tensor const& other) : Tensor() {
        this->_data = other._data;
        this->_shape = other._shape;
        this->_len = other._len;
    }

    explicit Tensor(shape_t const& shape) {
        this->_shape = shape;
        this->_len = 1;
        for (auto& dim : shape) {
            this->_len *= dim;
        }
        this->_data = std::vector<double>(this->_len);
    }

    static auto empty() -> Tensor {
        return {};
    }

    static auto plain(shape_t const& shape, double value) -> Tensor {
        auto tensor = Tensor(shape);
        for (auto i = size_t{0}; i < tensor._len; i++) {
            tensor._data[i] = value;
        }
        return tensor;
    }

    template<typename Gen>
    static auto from_generator(shape_t const& shape, Gen& gen) -> Tensor {
        auto tensor = Tensor(shape);
        for (auto i = size_t{0}; i < tensor._len; i++) {
            tensor._data[i] = gen();
        }
        return tensor;
    }

    template<typename Arr>
    static auto from_data(shape_t const& shape, Arr const& data) -> Tensor {
        auto tensor = Tensor(shape);
        for (auto i = size_t{0}; i < tensor._len; i++) {
            tensor._data[i] = data[i];
        }
        return tensor;
    }

    auto fill(double val) -> void {
        for (auto i = size_t{0}; i < this->_len; i++) {
            this->_data[i] = val;
        }
    }

    auto size() const -> size_t {
        return this->_len;
    }

    auto shape() const -> shape_t {
        return this->_shape;
    }

    friend auto operator<<(std::ostream& os, Tensor const& tensor) -> std::ostream&;

    // Elementwise binary op on two tensors
    template<typename Op>
    auto ew_bin(const Tensor& other) const -> Tensor {
        assert_ew_shape_match(this->_shape, other._shape);
        auto tensor = Tensor(this->_shape);
        auto op = Op{};
        for (auto i = size_t{0}; i < tensor.size(); i++) {
            tensor._data[i] = op(this->_data[i], other._data[i]);
        }
        return tensor;
    }

    // Binary op on elements of Tensor and a scalar
    template<typename Op>
    auto sc_bin(const double& other) const -> Tensor {
        auto tensor = Tensor(this->_shape);
        auto op = Op{};
        for (auto i = size_t{0}; i < tensor.size(); i++) {
            tensor._data[i] = op(this->_data[i], other);
        }
        return tensor;
    }

    // Accumulative binary op on two tensors (e.g. a += b)
    template<typename Op>
    auto ew_accum_bin(const Tensor& other) -> void {
        assert_ew_shape_match(this->_shape, other._shape);
        auto op = Op{};
        for (auto i = size_t{0}; i < this->size(); i++) {
            this->_data[i] = op(this->_data[i], other._data[i]);
        }
    }

    // Accumulative binary op on elements of Tensor and a scalar
    template<typename Op>
    auto sc_accum_bin(const double& other) -> void {
        auto op = Op{};
        for (auto i = size_t{0}; i < this->size(); i++) {
            this->_data[i] = op(this->_data[i], other);
        }
    }

    // Accumulative unary op on elements of Tensor
    template<typename Op>
    auto ew_accum_un() -> void {
        Op op;
        for (auto i = size_t{0}; i < this->size(); i++) {
            this->_data[i] = op(this->_data[i]);
        }
    }

    // Unary op on elements of Tensor
    template<typename Op>
    auto ew_un() const -> Tensor {
        Tensor tensor(this->_shape);
        auto op = Op{};
        for (auto i = size_t{0}; i < tensor.size(); i++) {
            tensor._data[i] = op(this->_data[i]);
        }
        return tensor;
    }

    // Elementwise binary op on elements of l and r put into existing Tensor object result
    template<typename Op>
    static auto ew_bin_ex(Tensor& result, Tensor const& l, Tensor const& r) -> void {
        auto op = Op{};
        for (auto i = size_t{0}; i < l.size(); i++) {
            result._data[i] = op(l._data[i], r._data[i]);
        }
    }

    // Elementwise binary op on elements of l and scalar r put into existing Tensor object result
    template<typename Op>
    static auto sc_bin_ex(Tensor& result, Tensor const& l, double r) -> void {
        auto op = Op{};
        for (auto i = size_t{0}; i < l.size(); i++) {
            result._data[i] = op(l._data[i], r);
        }
    }

    // Elementwise unary op on elements of l put into existing Tensor object result
    template<typename Op>
    static auto ew_un_ex(Tensor& result, Tensor& l) -> void {
        auto op = Op{};
        for (auto i = size_t{0}; i < l.size(); i++) {
            result._data[i] = op(l._data[i]);
        }
    }

    auto matmul(Tensor const& other) const -> Tensor {
        assert_matmul_shape_match(this->_shape, other._shape);
        // 2d matmul
        if (this->_shape.size() == 2) {
            auto l_n = this->_shape[0];
            auto l_m = this->_shape[1];
            auto r_m = other._shape[1];

            auto result = Tensor({this->_shape[0], other._shape[1]});
            __matmul_2d(this->_data.begin(), other._data.begin(), result._data.begin(), l_n, l_m, r_m);
            return result;
        }

        // for matmul other than 2d
        // for n-d array let shape s = (d0, d1, ..., dn-2, dn-1)
        // we have to perform d0*...*dn-3 2d matmuls on matrices which shape are (dn-2 dn-1)

        auto shape_size = this->_shape.size();
        auto l_n = this->_shape[shape_size - 2];
        auto l_m = this->_shape[shape_size - 1];
        auto r_n = other._shape[shape_size - 2];
        auto r_m = other._shape[shape_size - 1];

        auto result_shape = shape_t(this->_shape.begin(), this->_shape.end() - 2);
        result_shape.push_back(l_n);
        result_shape.push_back(r_m);

        auto result = Tensor(result_shape);

        auto l_begin = this->_data.begin();
        auto r_begin = other._data.begin();
        auto res_begin = result._data.begin();
        auto res_end = result._data.end();

        auto l_step = l_n * l_m;
        auto r_step = r_n * r_m;
        auto res_step = l_n * r_m;

        do {
            __matmul_2d(l_begin, r_begin, res_begin, l_n, l_m, r_m);
            l_begin += l_step;
            r_begin += r_step;
            res_begin += res_step;
        } while (res_begin < res_end);

        return result;
    }

    static auto matmul_ex(Tensor& result, Tensor const& l, Tensor const& r) -> void {
        if (l._shape.size() == 2) {
            __matmul_2d(l._data.begin(),
                        r._data.begin(),
                        result._data.begin(),
                        l._shape[0], l._shape[1], r._shape[1]);
            return;
        }

        auto shape_size = l._shape.size();
        auto l_n = l._shape[shape_size - 2];
        auto l_m = l._shape[shape_size - 1];
        auto r_n = r._shape[shape_size - 2];
        auto r_m = r._shape[shape_size - 1];

        auto l_begin = l._data.begin();
        auto r_begin = r._data.begin();
        auto res_begin = result._data.begin();
        auto res_end = result._data.end();

        auto l_step = l_n * l_m;
        auto r_step = r_n * r_m;
        auto res_step = l_m * r_n;

        do {
            __matmul_2d(l_begin, r_begin, res_begin, l_n, l_m, r_m);
            l_begin += l_step;
            r_begin += r_step;
            res_begin += res_step;
        } while (res_begin < res_end);
    }

    auto operator[](size_t idx) -> double& {
        return this->_data[idx];
    }

    auto at(shape_t const& shape) -> double& {
        return this->_data[__idx_nd_to_1d(this->_shape, shape)];
    }

    auto at(size_t idx) -> double& {
        return this->_data[idx];
    }

    auto data() const -> const std::vector<double>& {
        return this->_data;
    }

    auto rows() const -> std::vector<Tensor> {
        auto result = std::vector<Tensor>{};

        size_t row_size = this->_shape[1];
        auto data_at = this->_data.begin();
        auto data_end = this->_data.end();

        do {
            Tensor row;
            row._shape = {row_size, 1};
            row._len = row_size;
            row._data = std::vector<double>(data_at, data_at + row_size);

            result.push_back(row);

            data_at += row_size;
        } while (data_at < data_end);

        return result;
    }

    // std::vector<Tensor> cols() const;

    auto transpose() const -> Tensor {
        // 2d transposition
        auto result = Tensor({this->_shape[1], this->_shape[0]});

        for (auto i = size_t{0}; i < this->_shape[0]; i++) {
            for (auto j = size_t{0}; j < this->_shape[1]; j++) {
                result._data[i * this->_shape[1] + j] = this->_data[j * this->_shape[0] + i];
            }
        }

        return result;
    }

    auto transpose_in_place() -> void {
        std::reverse(this->_shape.begin(), this->_shape.end());

        for (auto i = size_t{0}; i < this->_shape[0]; i++) {
            for (auto j = size_t{0}; j < this->_shape[1]; j++) {
                std::swap(this->_data[i * this->_shape[1] + j], this->_data[j * this->_shape[0] + i]);
            }
        }
    }
};

using pTensor = std::shared_ptr<Tensor>;

auto make_ptensor_empty() -> pTensor {
    return std::make_shared<Tensor>();
}

auto make_ptensor_plain(shape_t const& shape, double const& val) -> pTensor {
    auto tensor = std::make_shared<Tensor>(shape);
    tensor->fill(val);
    return tensor;
}

template<typename Gen>
auto make_ptensor_from_gen(shape_t const& shape, Gen& gen) -> pTensor {
    auto tensor = std::make_shared<Tensor>(shape);
    for (size_t i = 0; i < tensor->size(); i++) {
        (*tensor)[i] = gen();
    }
    return tensor;
}

auto operator<<(std::ostream& os, Tensor const& tensor) -> std::ostream& {
    print_ndarray(os, tensor._data, tensor._shape);
    return os;
}


/*
 * PLUS (+) operator: binary
 */

inline auto operator+(const Tensor& l, const Tensor& r) -> Tensor {
    return l.ew_bin<ops::bin::plus>(r);
}

inline auto operator+(const Tensor& l, const double& r) -> Tensor {
    return l.sc_bin<ops::bin::plus>(r);
}

inline auto operator+(const double& l, const Tensor& r) -> Tensor {
    return r.sc_bin<ops::bin::plus>(l);
}

inline auto operator+=(Tensor& l, const Tensor& r) -> Tensor& {
    l.ew_accum_bin<ops::bin::plus>(r);
    return l;
}

inline auto operator+=(Tensor& l, const double& r) -> Tensor& {
    l.sc_accum_bin<ops::bin::plus>(r);
    return l;
}

/*
 * MINUS (-) operator: unary, binary
 */

inline auto operator-(const Tensor& l) -> Tensor {
    return l.ew_un<ops::un::minus>();
}

inline auto operator-(const Tensor& l, const Tensor& r) -> Tensor {
    return l.ew_bin<ops::bin::minus>(r);
}

inline auto operator-(const Tensor& l, const double& r) -> Tensor {
    return l.sc_bin<ops::bin::minus>(r);
}

inline auto operator-(const double& l, const Tensor& r) -> Tensor {
    return (-r).sc_bin<ops::bin::plus>(l);
}

inline auto operator-=(Tensor& l, const Tensor& r) -> Tensor& {
    l.ew_accum_bin<ops::bin::minus>(r);
    return l;
}

inline auto operator-=(Tensor& l, const double& r) -> Tensor& {
    l.sc_accum_bin<ops::bin::minus>(r);
    return l;
}

/*
 * POW (^) operator
 */

inline auto operator^(const Tensor& l, const Tensor& r) -> Tensor {
    return l.ew_bin<ops::bin::pow>(r);
}

inline auto operator^(const Tensor& l, const double& r) -> Tensor {
    return l.sc_bin<ops::bin::pow>(r);
}

inline auto operator^(const double& l, const Tensor& r) -> Tensor {
    return Tensor::plain(r.shape(), l).ew_bin<ops::bin::pow>(r);
}

/*
 * MATMUL (%) operator
 */

inline auto operator%(const Tensor& l, const Tensor& r) -> Tensor {
    return l.matmul(r);
}

/*
 * MULT (*) operator
 */

inline auto operator*(const Tensor& l, const Tensor& r) -> Tensor {
    return l.ew_bin<ops::bin::mult>(r);
}

inline auto operator*(const Tensor& l, const double& r) -> Tensor {
    return l.sc_bin<ops::bin::mult>(r);
}

inline auto operator*(const double& l, const Tensor& r) -> Tensor {
    return r.sc_bin<ops::bin::mult>(l);
}

/*
 * DIV (/) operator
 */

inline auto operator/(const Tensor& l, const Tensor& r) -> Tensor {
    return l.ew_bin<ops::bin::div>(r);
}

inline auto operator/(const Tensor& l, const double& r) -> Tensor {
    return l.sc_bin<ops::bin::div>(r);
}

inline auto operator/(const double& l, const Tensor& r) -> Tensor {
    return Tensor::plain(r.shape(), l).ew_bin<ops::bin::div>(r);
}

/*
 * Transposition
 */

inline auto T(Tensor& l) -> Tensor {
    return l.transpose();
}

}
