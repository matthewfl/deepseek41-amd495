#include "ds41/native_formats.hpp"
#include "ds41/native_gpu.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
using namespace ds41;
using namespace ds41::native;
#define CHECK(x)                                                               \
  do {                                                                         \
    if (!(x))                                                                  \
      throw std::runtime_error("check failed: " #x);                           \
  } while (0)
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::runtime_error("usage: ds41-native-device-test CATALOG");
    ExpertStore store(argv[1]);
    ExpertCache cache(store.source_identity(), 18800640, 1,
                      [&](const RepresentationKey &k, std::stop_token stop) {
                        return store.load(k.expert, stop);
                      });
    RepresentationKey key{
        {ExpertFamily::main, 0, 0}, "e2m1_ue8m0_block32", "official"};
    auto lease = cache.request(key, 18800640).get();
    std::vector<std::uint16_t> x(5120);
    unsigned random = 495;
    for (auto &v : x) {
      random = random * 1664525u + 1013904223u;
      v = float_to_bf16(float(int(random % 4097) - 2048) / 512);
    }
    auto linear = [&](const Activations &a, const std::string &name, int n) {
      std::span<const std::uint8_t> w, s;
      for (auto &p : lease->blob().parts)
        if (p.projection == name) {
          auto bytes = std::span(reinterpret_cast<const std::uint8_t *>(
                                     lease->blob().data.data() + p.offset),
                                 p.bytes);
          if (p.kind == "weight")
            w = bytes;
          else
            s = bytes;
        }
      return reference_fp4_linear(a, w, s, n);
    };
    auto a = quantize_activations(x, 1, 5120);
    auto gate = linear(a, "w1", 2304), up = linear(a, "w3", 2304);
    std::array<std::vector<std::uint16_t>, 2> expected;
    std::array<float, 2> routes{.125f, 1.5f};
    for (int i = 0; i < 2; ++i) {
      std::array route{routes[i]};
      expected[i] =
          linear(quantize_activations(
                     reference_swiglu(gate, up, 1, 2304, route), 1, 2304),
                 "w2", 5120);
    }
    CHECK(NativeDeviceExpert::allocated_payload_bytes() == 0);
    auto device = NativeDeviceExpert::upload(lease);
    CHECK(device->source_identity() == store.source_identity());
    CHECK(device->key() == key);
    CHECK(NativeDeviceExpert::allocated_payload_bytes() == 18800640);
    auto rejects = [](auto call) {
      bool rejected = false;
      try {
        call();
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      CHECK(rejected);
    };
    rejects([&] { NativeExpertRun invalid(device, x, -1.0f); });
    rejects([&] {
      NativeExpertRun invalid(device, std::span(x).first(512), 1.0f);
    });
    auto nonfinite = x;
    nonfinite[0] = 0x7fc0;
    rejects([&] { NativeExpertRun invalid(device, nonfinite, 1.0f); });
    rejects([&] { NativeDeviceExpert::upload({}); });
    auto malformed = std::make_shared<ExpertBlob>(lease->blob());
    malformed->parts[1].offset = malformed->parts[0].offset;
    auto bad_version = std::make_shared<ExpertVersion>(key, malformed);
    rejects([&] { NativeDeviceExpert::upload(bad_version); });
    CHECK(NativeDeviceExpert::allocated_payload_bytes() == 18800640);
    bad_version.reset();
    malformed.reset();
    std::weak_ptr<const NativeDeviceExpert> weak = device;
    auto run1 = std::make_unique<NativeExpertRun>(device, x, routes[0]);
    auto run2 = std::make_unique<NativeExpertRun>(device, x, routes[1]);
    device.reset();
    lease.reset();
    cache.set_budget(0);
    CHECK(cache.stats().resident_bytes == 0);
    CHECK(!weak.expired());
    CHECK(run1->result() == expected[0]);
    CHECK(run1->ready());
    run1.reset();
    CHECK(!weak.expired());
    CHECK(run2->result() == expected[1]);
    run2.reset();
    CHECK(weak.expired());
    CHECK(NativeDeviceExpert::allocated_payload_bytes() == 0);
    cache.set_budget(18800640);
    lease = cache.request(key, 18800640).get();
    device = NativeDeviceExpert::upload(lease);
    weak = device;
    {
      NativeExpertRun abandoned(device, x, 1.5f);
      device.reset();
    }
    CHECK(weak.expired());
    CHECK(NativeDeviceExpert::allocated_payload_bytes() == 0);
    std::cout << "{\"status\":\"PASS\",\"concurrent_streams\":2,\"exact_"
                 "outputs\":10240,\"cpu_released_while_gpu_retained\":true,"
                 "\"gpu_payload_bytes_after_release\":0}\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
