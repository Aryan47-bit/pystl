#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/make_iterator.h>
#include <vector>
#include <map>
#include "robin_hood.h"
#include <algorithm>
#include <omp.h>
#include <stdexcept>
#include <execution>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <atomic>
#include <memory>

namespace nb = nanobind;

template <typename T>
void gilDrop(size_t size, T&& op) {
    if (size < 100000) {
        op();
    } else {
        nb::gil_scoped_release release; 
        op();
    }
}

void rsort(int* raw, long long sz) {
    std::vector<int> buffer(sz);
    int* src = raw;
    int* dst = buffer.data();
    int max_threads = omp_get_max_threads();
    std::vector<std::vector<int>> thread_counts(max_threads, std::vector<int>(256, 0));

    for (int shift = 0; shift < 32; shift += 8) {
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            int num_threads = omp_get_num_threads();
            for (int i = 0; i < 256; i++) thread_counts[tid][i] = 0;

            long long chunk = sz / num_threads;
            long long start = tid * chunk;
            long long end = (tid == num_threads - 1) ? sz : start + chunk;

            for (long long i = start; i < end; i++) {
                unsigned char byte = ((unsigned int)src[i] >> shift) & 0xFF;
                if (shift == 24) byte ^= 128;
                thread_counts[tid][byte]++;
            }
            #pragma omp barrier
            #pragma omp single
            {
                int total = 0;
                for (int bin = 0; bin < 256; bin++) {
                    for (int t = 0; t < num_threads; t++) {
                        int count = thread_counts[t][bin];
                        thread_counts[t][bin] = total;
                        total += count;
                    }
                }
            }
            for (long long i = start; i < end; i++) {
                unsigned char byte = ((unsigned int)src[i] >> shift) & 0xFF;
                if (shift == 24) byte ^= 128;
                int dest_idx = thread_counts[tid][byte]++;
                dst[dest_idx] = src[i];
            }
        }
        std::swap(src, dst);
    }
    if (src != raw) {
        std::memcpy(raw, buffer.data(), sz * sizeof(int));
    }
}

class Vector {
    std::vector<int> vec;
    std::shared_ptr<std::atomic<size_t>> active_views = std::make_shared<std::atomic<size_t>>(0);

    void check_no_active_views() const {
        if (active_views->load(std::memory_order_acquire) > 0) {
            throw std::runtime_error(
                "Cannot resize or reallocate pystl.vector while a zero-copy buffer view is active"
            );
        }
    }

    size_t resolve_index(std::ptrdiff_t index) const {
        std::ptrdiff_t sz = static_cast<std::ptrdiff_t>(vec.size());
        if (index < 0) index += sz;
        if (index < 0 || index >= sz) {
            throw nb::index_error("Vector index out of range");
        }
        return static_cast<size_t>(index);
    }

public:
    Vector() = default;
    Vector(int n) : vec(n) {}

    void set(int index, int val) { vec.at(index) = val; }
    int get(int index) { return vec.at(index); }

    void set_item(std::ptrdiff_t index, int val) { vec[resolve_index(index)] = val; }
    int get_item(std::ptrdiff_t index) const { return vec[resolve_index(index)]; }
    void del_item(std::ptrdiff_t index) {
        check_no_active_views();
        vec.erase(vec.begin() + resolve_index(index));
    }
    bool contains(int val) const {
        return std::find(vec.begin(), vec.end(), val) != vec.end();
    }

    void append(int val) {
        check_no_active_views();
        vec.push_back(val);
    }
    size_t size() const { return vec.size(); }
    size_t maxsize() const { return vec.max_size(); }
    void resize(int n) {
        check_no_active_views();
        vec.resize(n);
    }
    size_t capacity() const { return vec.capacity(); }
    bool isEmpty() const { return vec.empty(); }
    void reserve(int n) {
        check_no_active_views();
        vec.reserve(n);
    }
    void shrink_to_fit() {
        check_no_active_views();
        vec.shrink_to_fit();
    }
    int* data() { return vec.data(); }

    nb::capsule create_view_capsule(nb::handle self_handle) {
        active_views->fetch_add(1, std::memory_order_relaxed);

        struct ViewGuard {
            std::shared_ptr<std::atomic<size_t>> views;
            nb::object owner_ref;
        };

        auto* guard = new ViewGuard{
            active_views,
            nb::borrow<nb::object>(self_handle)
        };

        return nb::capsule(guard, [](void* p) noexcept {
            auto* g = static_cast<ViewGuard*>(p);
            g->views->fetch_sub(1, std::memory_order_release);
            delete g;
        });
    }
    
    void add_scalar(int val) {
        int* raw = vec.data();
        long long sz = static_cast<long long>(vec.size());
        gilDrop(sz, [&]() {
            #pragma omp parallel for
            for (long long i = 0; i < sz; i++) {
                raw[i] += val;
            }
        });
    }
    
    void fill(int val = 0) {
        int* raw = vec.data();
        long long sz = static_cast<long long>(vec.size());
        gilDrop(sz, [&]() {
            #pragma omp parallel for
            for (long long i = 0; i < sz; i++) {
                raw[i] = val;
            }
        });
    }
    
    void sort() {
        nb::gil_scoped_release release;
        rsort(vec.data(), vec.size());
    }
    
    long long sum() {
        int* raw = vec.data();
        long long finalSum = 0;
        long long sz = static_cast<long long>(vec.size());
        
        gilDrop(sz, [&]() {
            long long localSum = 0; 
            
            #pragma omp parallel for reduction(+:localSum)
            for (long long i = 0; i < sz; i++) {
                localSum += raw[i];
            }
            
            finalSum = localSum; 
        });
        return finalSum;
    }
    
    int max() {
        if (vec.empty()) {
            throw std::runtime_error("Empty Vector"); 
        }
        int* raw = vec.data();
        long long sz = static_cast<long long>(vec.size());
        int finalMax = raw[0];

        gilDrop(sz, [&]() {
            int globalMax = finalMax; 
            
            #pragma omp parallel
            {
                int threadMax = globalMax;
                #pragma omp for
                for (long long i = 0; i < sz; i++) {
                    if (raw[i] > threadMax) {
                        threadMax = raw[i];
                    }
                }               
                #pragma omp critical
                {
                    if (threadMax > globalMax) {
                        globalMax = threadMax;
                    }
                }
            }
            finalMax = globalMax; 
        });
        return finalMax;
    }

    int min() {
        if (vec.empty()) {
            throw std::runtime_error("Empty Vector.");
        }
        int* raw = vec.data();
        long long sz = static_cast<long long>(vec.size());
        int finalMin = raw[0];
        
        gilDrop(sz, [&]() {
            int globalMin = finalMin; 
            
            #pragma omp parallel
            {
                int threadMin = globalMin;
                #pragma omp for
                for (long long i = 0; i < sz; i++) {
                    if (raw[i] < threadMin) {
                        threadMin = raw[i]; 
                    }
                }
                #pragma omp critical
                {
                    if (threadMin < globalMin) {
                        globalMin = threadMin;
                    }
                }
            }
            finalMin = globalMin; 
        });
        return finalMin;
    }

    void from_numpy(nb::ndarray<const int, nb::c_contig> arr) {
        check_no_active_views();
        size_t sz = arr.size();
        vec.resize(sz);
        gilDrop(sz, [&]() {
            std::memcpy(vec.data(), arr.data(), sz * sizeof(int));
        });
    }
};

class Map {
    std::map<int, int> map;
public:
    Map() = default;

    void set(int key, int val) { 
        map[key] = val; 
    }

    int get(int key) {
        auto it = map.find(key);
        if (it == map.end()) {
            throw nb::key_error("Key not found in pystl.map");
        }
        return it->second;
    }

    bool contains(int key) { 
        return map.find(key) != map.end(); 
    }

    void erase(int key) {
        if (map.erase(key) == 0) {
            throw nb::key_error("Key not found in pystl.map");
        }
    }

    size_t size() const { return map.size(); }
    bool isEmpty() const { return map.empty(); }
    void clear() { map.clear(); }
        
    nb::ndarray<nb::numpy, int, nb::shape<-1>> lower_bound_batch(
        nb::ndarray<const int, nb::c_contig> queries,
        int not_found = -1) 
    {
        long long sz = static_cast<long long>(queries.size());
        const int* q_ptr = queries.data();
        int* out = new int[sz];

        gilDrop(sz, [&]() {
            #pragma omp parallel for if(sz >= 10000)
            for (long long i = 0; i < sz; i++) {
                auto it = map.lower_bound(q_ptr[i]);
                out[i] = (it != map.end()) ? it->first : not_found;
            }
        });

        nb::capsule deleter(out, [](void *p) noexcept {
            delete[] static_cast<int*>(p);
        });
        return nb::ndarray<nb::numpy, int, nb::shape<-1>>(out, { (size_t)sz }, deleter);
    }

    void bulk_update(nb::ndarray<const int, nb::c_contig> keys, 
                     nb::ndarray<const int, nb::c_contig> vals) {
        
        if (keys.size() != vals.size()) {
            throw std::invalid_argument("Keys and values arrays must be the same size");
        }

        const int* k_ptr = keys.data();
        const int* v_ptr = vals.data();
        size_t sz = keys.size();

        if (sz > 1000) {
            nb::gil_scoped_release release;
            for (size_t i = 0; i < sz; i++) {
                map[k_ptr[i]] = v_ptr[i];
            }
        } else {
            for (size_t i = 0; i < sz; i++) {
                map[k_ptr[i]] = v_ptr[i];
            }
        }
    }

    std::pair<int, int> lower_bound(int key) {
        auto it = map.lower_bound(key);
        if (it == map.end()) {
            throw nb::key_error("No key found >= target");
        }
        return {it->first, it->second};
    }

    std::pair<int, int> upper_bound(int key) {
        auto it = map.upper_bound(key);
        if (it == map.end()) {
            throw nb::key_error("No key found > target");
        }
        return {it->first, it->second};
    }

    nb::ndarray<nb::numpy, int, nb::shape<-1>> keys_array() {
        size_t sz = map.size();
        int* buffer = new int[sz]; 
        
        size_t i = 0;
        for (const auto& item : map) {
            buffer[i++] = item.first;
        }

        nb::capsule deleter(buffer, [](void *p) noexcept {
            delete[] static_cast<int*>(p);
        });
        
        return nb::ndarray<nb::numpy, int, nb::shape<-1>>(
            buffer, 
            { sz }, 
            deleter
        );
    }

    std::map<int, int>& get_map() { return map; }
};

class UnorderedMap {
    robin_hood::unordered_map<int, int> umap;
public:
    UnorderedMap() = default;

    void set(int key, int val) { 
        umap[key] = val; 
    }
 
    nb::ndarray<nb::numpy, int, nb::shape<-1>> bulk_get(
        nb::ndarray<const int, nb::c_contig> keys,
        int default_val = -1) 
    {
        long long sz = static_cast<long long>(keys.size());
        const int* k_ptr = keys.data();
        int* out = new int[sz];

        gilDrop(sz, [&]() {
            #pragma omp parallel for if(sz >= 100000)
            for (long long i = 0; i < sz; i++) {
                auto it = umap.find(k_ptr[i]);
                out[i] = (it != umap.end()) ? it->second : default_val;
            }
        });

        nb::capsule deleter(out, [](void *p) noexcept {
            delete[] static_cast<int*>(p);
        });
        return nb::ndarray<nb::numpy, int, nb::shape<-1>>(out, { (size_t)sz }, deleter);
    }   

    int get(int key) {
        auto it = umap.find(key);
        if (it == umap.end()) {
            throw nb::key_error("Key not found in pystl.unordered_map");
        }
        return it->second;
    }

    bool contains(int key) { 
        return umap.find(key) != umap.end(); 
    }

    void erase(int key) {
        if (umap.erase(key) == 0) {
            throw nb::key_error("Key not found in pystl.unordered_map");
        }
    }

    size_t size() const { return umap.size(); }
    bool isEmpty() const { return umap.empty(); }
    void clear() { umap.clear(); }
    
    void reserve(size_t n) { umap.reserve(n); }

    void bulk_update(nb::ndarray<const int, nb::c_contig> keys, 
                     nb::ndarray<const int, nb::c_contig> vals) {
        
        if (keys.size() != vals.size()) {
            throw std::invalid_argument("Keys and values arrays must be the same size");
        }

        const int* k_ptr = keys.data();
        const int* v_ptr = vals.data();
        long long sz = static_cast<long long>(keys.size());

        umap.reserve(umap.size() + sz);

        if (sz < 100000) {
            nb::gil_scoped_release release;
            for (long long i = 0; i < sz; i++) {
                umap[k_ptr[i]] = v_ptr[i];
            }
        } else {
            nb::gil_scoped_release release;
            int num_threads = omp_get_max_threads();
            
            std::vector<robin_hood::unordered_map<int, int>> local_maps(num_threads);

            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
             
                local_maps[tid].reserve(sz / num_threads + 100);

                #pragma omp for nowait
                for (long long i = 0; i < sz; i++) {
                    local_maps[tid][k_ptr[i]] = v_ptr[i];
                }
            }

            for (int t = 0; t < num_threads; t++) {
                for (const auto& kv : local_maps[t]) {
                    umap[kv.first] = kv.second;
                }
            }
        }
    }

    nb::ndarray<nb::numpy, int, nb::shape<-1>> keys_array() {
        size_t sz = umap.size();
        int* buffer = new int[sz]; 
        
        size_t i = 0;
        for (const auto& item : umap) {
            buffer[i++] = item.first;
        }
        
        nb::capsule deleter(buffer, [](void *p) noexcept {
            delete[] static_cast<int*>(p);
        });
        
        return nb::ndarray<nb::numpy, int, nb::shape<-1>>(
            buffer, { sz }, deleter
        );
    }

    robin_hood::unordered_map<int, int>& get_map() { return umap; }
};


NB_MODULE(pystl, m) {
    nb::class_<Vector>(m, "vector") 
        .def(nb::init<>())
        .def(nb::init<int>())
        .def("set", &Vector::set)
        .def("append", &Vector::append)
        .def("get", &Vector::get)
        .def("__setitem__", &Vector::set_item)
        .def("__getitem__", &Vector::get_item)
        .def("__delitem__", &Vector::del_item)
        .def("__contains__", &Vector::contains)
        .def("size", &Vector::size)
        .def("__len__", &Vector::size)
        .def("maxsize", &Vector::maxsize)
        .def("resize", &Vector::resize)
        .def("capacity", &Vector::capacity)
        .def("isEmpty", &Vector::isEmpty)
        .def("reserve", &Vector::reserve)
        .def("shrink_to_fit", &Vector::shrink_to_fit)
        .def("add_scalar", &Vector::add_scalar)
        .def("sort", &Vector::sort)
        .def("sum", &Vector::sum)
        .def("from_numpy", &Vector::from_numpy)
        .def("fill", &Vector::fill, nb::arg("val") = 0)
        .def("max", &Vector::max)
        .def("min", &Vector::min)
        .def("to_numpy", [](nb::handle self_handle) {
            Vector& v = nb::cast<Vector&>(self_handle);
            static int empty_buf = 0;
            int* ptr = v.size() > 0 ? v.data() : &empty_buf;
            return nb::ndarray<nb::numpy, int, nb::shape<-1>>(
                ptr, 
                { v.size() }, 
                v.create_view_capsule(self_handle)
            );
        })
        .def("to_memoryview", [](nb::handle self_handle) {
            Vector& v = nb::cast<Vector&>(self_handle);
            static int empty_buf = 0;
            int* ptr = v.size() > 0 ? v.data() : &empty_buf;

            nb::object ctypes = nb::module_::import_("ctypes");
            nb::object arr_type = ctypes.attr("c_int").attr("__mul__")(v.size());
            nb::object buf = arr_type.attr("from_address")(reinterpret_cast<std::uintptr_t>(ptr));
            buf.attr("_pystl_guard") = v.create_view_capsule(self_handle);

            nb::object mv = nb::module_::import_("builtins").attr("memoryview")(buf);
            return mv.attr("cast")("B").attr("cast")("i");
        });
        

    nb::class_<Map>(m, "map")
        .def(nb::init<>())
        .def("set", &Map::set)
        .def("__setitem__", &Map::set)
        .def("get", &Map::get)
        .def("__getitem__", &Map::get)
        .def("__contains__", &Map::contains)
        .def("erase", &Map::erase)
        .def("__delitem__", &Map::erase)
        .def("size", &Map::size)
        .def("__len__", &Map::size)
        .def("isEmpty", &Map::isEmpty)
        .def("clear", &Map::clear)
        .def("bulk_update", &Map::bulk_update)
        .def("lower_bound", &Map::lower_bound)
        .def("upper_bound", &Map::upper_bound)
        .def("keys_array", &Map::keys_array) 
        .def("lower_bound_batch", &Map::lower_bound_batch, nb::arg("queries"), nb::arg("not_found") = -1)
        .def("keys", [m](Map &self) {
            return nb::make_key_iterator(m, "key_iterator", 
                                         self.get_map().begin(), self.get_map().end());
        }, nb::keep_alive<0, 1>())
        .def("values", [m](Map &self) {
            return nb::make_value_iterator(m, "value_iterator", 
                                           self.get_map().begin(), self.get_map().end());
        }, nb::keep_alive<0, 1>())
        .def("items", [m](Map &self) {
            return nb::make_iterator(m, "item_iterator", 
                                     self.get_map().begin(), self.get_map().end());
        }, nb::keep_alive<0, 1>());        

    nb::class_<UnorderedMap>(m, "unordered_map")
        .def(nb::init<>())
        .def("set", &UnorderedMap::set)
        .def("__setitem__", &UnorderedMap::set)
        .def("get", &UnorderedMap::get)
        .def("__getitem__", &UnorderedMap::get)
        .def("__contains__", &UnorderedMap::contains)
        .def("erase", &UnorderedMap::erase)
        .def("__delitem__", &UnorderedMap::erase)
        .def("size", &UnorderedMap::size)
        .def("__len__", &UnorderedMap::size)
        .def("isEmpty", &UnorderedMap::isEmpty)
        .def("clear", &UnorderedMap::clear)
        .def("reserve", &UnorderedMap::reserve)
        .def("bulk_update", &UnorderedMap::bulk_update)
        .def("bulk_get", &UnorderedMap::bulk_get, nb::arg("keys"), nb::arg("default_val") = -1)
        .def("keys_array", &UnorderedMap::keys_array)
        .def("keys", [m](UnorderedMap &self) {
            return nb::make_key_iterator(m, "umap_key_iterator", 
                                         self.get_map().begin(), self.get_map().end());
        }, nb::keep_alive<0, 1>())
        .def("values", [m](UnorderedMap &self) {
            return nb::make_value_iterator(m, "umap_value_iterator", 
                                           self.get_map().begin(), self.get_map().end());
        }, nb::keep_alive<0, 1>())
        .def("items", [m](UnorderedMap &self) {
            return nb::make_iterator(m, "umap_item_iterator", 
                                     self.get_map().begin(), self.get_map().end());
        }, nb::keep_alive<0, 1>());
}