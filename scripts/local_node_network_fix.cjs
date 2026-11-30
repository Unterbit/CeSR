// Local emulator workaround for sandbox kernels that deny interface enumeration.
// Only synthesizes loopback metadata if Node's real call fails; it does not
// intercept sockets or simulate the Worker/D1 service.
const os = require('node:os');
const original = os.networkInterfaces;
os.networkInterfaces = function () {
  try { return original.call(os); }
  catch (error) {
    if (error.code !== 'ERR_SYSTEM_ERROR' || error.syscall !== 'uv_interface_addresses') throw error;
    return {lo: [{address:'127.0.0.1', netmask:'255.0.0.0', family:'IPv4', mac:'00:00:00:00:00:00', internal:true, cidr:'127.0.0.1/8'}]};
  }
};
