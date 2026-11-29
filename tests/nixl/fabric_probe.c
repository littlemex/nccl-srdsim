/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Prints the fabric and domain of every fi_getinfo entry for the hints NIXL's libfabric backend uses to list
 * network devices (getAvailableNetworkDevices in src/utils/libfabric/libfabric_common.cpp): an RDM endpoint
 * with FI_MSG, FI_RMA, FI_LOCAL_COMM and FI_REMOTE_COMM, mode FI_CONTEXT, every mr_mode bit but the two
 * deprecated ones. ci/nixl_topology.sh counts these to know how many rails NIXL should make, asking libfabric
 * rather than NIXL.
 */
#include <stdio.h>
#include <rdma/fabric.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>

int main(void)
{
	struct fi_info *hints = fi_allocinfo(), *info, *cur;
	int ret;

	if (!hints)
		return 2;
	hints->caps = FI_MSG | FI_RMA | FI_LOCAL_COMM | FI_REMOTE_COMM;
	hints->mode = FI_CONTEXT;
	hints->ep_attr->type = FI_EP_RDM;
	hints->domain_attr->mr_mode = ~3;
	ret = fi_getinfo(FI_VERSION(1, 18), NULL, NULL, 0, hints, &info);
	fi_freeinfo(hints);
	if (ret)
		return 1;
	for (cur = info; cur; cur = cur->next)
		if (cur->domain_attr && cur->domain_attr->name && cur->fabric_attr && cur->fabric_attr->name)
			printf("ENTRY %s %s %s\n", cur->fabric_attr->prov_name, cur->fabric_attr->name,
			       cur->domain_attr->name);
	fi_freeinfo(info);
	return 0;
}
