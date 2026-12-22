#include "gateway_output.hpp"
#include <iostream>
#include <limits>
using namespace marvin::native_io;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
int main() {
  GatewayOutput output;
  Packet p; p.kind = Kind::prepare; p.token = "supervisor-generation-1";
  p.values.assign(12, .2); p.requested_ns = 5000000100ULL;
  CHECK(!output.ready(100));
  CHECK(!output.prepare(p, 100, false));
  CHECK(!output.prepare(p, 99, true)); // expiry cannot be extended by transport
  CHECK(output.prepare(p, 100, true));
  CHECK(output.ready(100)); CHECK(!output.ready(p.requested_ns+1));
  output.start(7, 1000000000);
  CHECK(!output.ready(100)); CHECK(output.owns(7)); CHECK(!output.owns(6));
  Joints targets{}; targets.fill(.6);
  CHECK(output.command(targets, 7, 1000000000)[0] == .2);
  CHECK(std::abs(output.command(targets, 7, 2000000000)[0] - .4) < 1e-12);
  CHECK(output.command(targets, 7, 3000000000)[0] == .6);
  CHECK(output.sequence() == 3); CHECK(output.token() == p.token);
  output.rebind(8); CHECK(!output.owns(7)); CHECK(output.owns(8));
  output.stop(); CHECK(output.released()); CHECK(!output.owns(8)); CHECK(!output.ready(100));
  bool rejected = false;
  try { output.command(targets, 8, 4000000000); } catch (const std::logic_error &) { rejected = true; }
  CHECK(rejected);
  // The recorded rear calf limit can round one ULP outward after blending.
  for (double sign : {-1., 1.}) {
    p.values.assign(12, -.65 * sign);
    targets.fill(1.623156204 * sign);
    CHECK(output.prepare(p, 100, true));
    output.start(9, 1000000000);
    const auto near_end = output.command(targets, 9, 2999999999);
    for (double value : near_end) CHECK(value * sign < 1.623156204);
    CHECK(output.command(targets, 9, 3000000000) == targets);
    CHECK(output.command(targets, 9, 94000000000ULL) == targets);
    targets[11] = std::nextafter(targets[11], sign * 2.);
    CHECK(output.command(targets, 9, 94020000000ULL) == targets);
    CHECK(output.sequence() == 4);
    output.stop();
  }
  p.values[0] = std::numeric_limits<double>::quiet_NaN(); CHECK(!output.prepare(p, 100, true));
  p.values[0] = 0.; p.token.clear(); CHECK(!output.prepare(p, 100, true));
  std::cout << "Gateway preparation, blend, epoch and release checks passed\n";
}
