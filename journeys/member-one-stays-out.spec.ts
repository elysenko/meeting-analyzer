import { staysOut } from './stays-out.mjs';

export const contract = {
  name: 'member-one-stays-out',
  role: 'member-one',
  start: '/',
  ends: [{ kind: 'apiResult' }],
  description: 'Member one signs in, opens a meeting of their own, and is refused the meeting of member two.',
};

staysOut(contract.name, 'One');
